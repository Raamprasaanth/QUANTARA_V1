from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# QUANTARA
# STANDARDIZED FINAL EVALUATION
# ============================================================

print("=" * 75)
print("QUANTARA STANDARDIZED FINAL EVALUATION")
print("=" * 75)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

MODELS_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# IMPORT QUANTARA MODULES
# ============================================================

from hybrid_quantum_evaluation import (
    load_artifacts as load_v3_artifacts,
    prepare_hybrid_features
)

from quantara_v4_trainable import (
    hybrid_forward
)


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    print("\nLoading standardized test datasets...")

    X_test_scaled = pd.read_csv(
        PROCESSED_DIR /
        "X_test_scaled.csv"
    )

    X_test_pca = pd.read_csv(
        PROCESSED_DIR /
        "X_test_pca.csv"
    )

    y_test = pd.read_csv(
        PROCESSED_DIR /
        "y_test.csv"
    )

    if isinstance(
        y_test,
        pd.DataFrame
    ):

        y_test = y_test.iloc[
            :,
            0
        ]

    X_test_scaled = np.asarray(
        X_test_scaled,
        dtype=float
    )

    X_test_pca = np.asarray(
        X_test_pca,
        dtype=float
    )

    y_test = np.asarray(
        y_test
    ).reshape(
        -1
    )

    print(
        "Scaled Test Shape:",
        X_test_scaled.shape
    )

    print(
        "PCA Test Shape   :",
        X_test_pca.shape
    )

    print(
        "Test Labels      :",
        y_test.shape
    )

    return (
        X_test_scaled,
        X_test_pca,
        y_test
    )


# ============================================================
# LOAD CLASSICAL MODELS
# ============================================================

def load_classical_models():

    print(
        "\nLoading classical models..."
    )

    models = {

        "Classical Logistic Regression":
            joblib.load(
                MODELS_DIR /
                "logistic_regression.joblib"
            ),

        "Classical SVM":
            joblib.load(
                MODELS_DIR /
                "svm.joblib"
            ),

        "Classical Random Forest":
            joblib.load(
                MODELS_DIR /
                "random_forest.joblib"
            )
    }

    for name in models:

        print(
            f"Loaded: {name}"
        )

    return models


# ============================================================
# LOAD V4 ARTIFACTS
# ============================================================

def load_v4_artifacts():

    print(
        "\nLoading QUANTARA V4 artifacts..."
    )

    quantum_scaler = joblib.load(
        MODELS_DIR /
        "v4_quantum_angle_scaler.joblib"
    )

    quantum_weights = np.load(
        MODELS_DIR /
        "v4_quantum_weights.npy"
    )

    classical_weights = np.load(
        MODELS_DIR /
        "v4_classical_head_weights.npy"
    )

    classical_bias = np.load(
        MODELS_DIR /
        "v4_classical_head_bias.npy"
    )

    parameters = np.concatenate(

        [

            np.asarray(
                quantum_weights
            ).reshape(
                -1
            ),

            np.asarray(
                classical_weights
            ).reshape(
                -1
            ),

            np.asarray(
                classical_bias
            ).reshape(
                -1
            )
        ]
    )

    print(
        "Loaded: v4_quantum_angle_scaler"
    )

    print(
        "Loaded: v4_quantum_weights"
    )

    print(
        "Loaded: v4_classical_head_weights"
    )

    print(
        "Loaded: v4_classical_head_bias"
    )

    print(
        "V4 Parameter Vector Shape:",
        parameters.shape
    )

    return {

        "quantum_scaler":
            quantum_scaler,

        "parameters":
            parameters
    }


# ============================================================
# SAFE PROBABILITY EXTRACTION
# ============================================================

def get_probabilities(
    model,
    X
):
    """Return validated one-dimensional positive-class probabilities."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"Model input must be a 2D numeric feature matrix. Received shape: {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("Model input contains NaN or infinite values.")
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        probabilities = 1.0 / (1.0 + np.exp(-scores))
    else:
        probabilities = model.predict(X)
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    return np.clip(probabilities, 0.0, 1.0)


# ============================================================
# RESOLVE V3 FEATURE OUTPUT
# ============================================================

def resolve_feature_matrix(
    pipeline_output,
    expected_samples,
    expected_features=None
):
    """Resolve the final model-compatible matrix from V3 pipeline output."""
    candidates = []
    def collect(value):
        if isinstance(value, (tuple, list)):
            for item in value:
                collect(item)
            return
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError):
            return
        if array.ndim == 2 and array.shape[0] == expected_samples:
            candidates.append(array)
    collect(pipeline_output)
    if not candidates:
        raise ValueError("Unable to identify a valid V3 feature matrix from prepare_hybrid_features() output.")
    if expected_features is not None:
        matching = [c for c in candidates if c.shape[1] == expected_features]
        if matching:
            return matching[-1]
    return candidates[-1]


# ============================================================
# VALIDATE MODEL FEATURE MATRIX
# ============================================================

def validate_model_features(
    model,
    X,
    model_name
):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"{model_name} received invalid feature shape: {X.shape}")
    expected_features = getattr(model, "n_features_in_", None)
    if expected_features is not None and X.shape[1] != expected_features:
        raise ValueError(f"{model_name} expects {expected_features} features, but received {X.shape[1]}.")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{model_name} input contains NaN or infinite values.")
    return X

# ============================================================
# CALCULATE STANDARDIZED METRICS
# ============================================================

def calculate_standardized_metrics(
    y_true,
    probabilities,
    predictions
):

    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[
                0,
                1
            ]
        ).ravel()
    )

    specificity = (

        tn /
        (
            tn +
            fp
        )

        if (
            tn + fp
        ) > 0

        else 0.0
    )

    sensitivity = (

        tp /
        (
            tp +
            fn
        )

        if (
            tp + fn
        ) > 0

        else 0.0
    )

    metrics = {

        "Accuracy":
            accuracy_score(
                y_true,
                predictions
            ),

        "Precision":
            precision_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "Recall":
            recall_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "F1-score":
            f1_score(
                y_true,
                predictions,
                zero_division=0
            ),

        "ROC-AUC":
            roc_auc_score(
                y_true,
                probabilities
            ),

        "Balanced Accuracy":
            balanced_accuracy_score(
                y_true,
                predictions
            ),

        "MCC":
            matthews_corrcoef(
                y_true,
                predictions
            ),

        "Sensitivity":
            sensitivity,

        "Specificity":
            specificity,

        "True Negatives":
            int(
                tn
            ),

        "False Positives":
            int(
                fp
            ),

        "False Negatives":
            int(
                fn
            ),

        "True Positives":
            int(
                tp
            )
    }

    return metrics


# ============================================================
# BENCHMARK PREDICTION FUNCTION
# ============================================================

def benchmark_prediction(
    prediction_function,
    repeats=3
):

    times = []

    output = None

    for _ in range(
        repeats
    ):

        start_time = (
            time.perf_counter()
        )

        output = (
            prediction_function()
        )

        elapsed = (

            time.perf_counter()
            -
            start_time
        )

        times.append(
            elapsed
        )

    average_time = float(
        np.mean(
            times
        )
    )

    return (

        average_time,

        output
    )


# ============================================================
# EVALUATE CLASSICAL MODEL
# ============================================================

def evaluate_classical_model(
    name,
    model,
    X_test,
    y_test
):

    print(
        f"\nEvaluating {name}..."
    )

    def prediction_function():

        probabilities = (
            get_probabilities(
                model,
                X_test
            )
        )

        predictions = (

            probabilities >= 0.5

        ).astype(
            int
        )

        return (
            probabilities,
            predictions
        )

    prediction_time, output = (
        benchmark_prediction(
            prediction_function
        )
    )

    probabilities, predictions = output

    metrics = (
        calculate_standardized_metrics(

            y_test,

            probabilities,

            predictions
        )
    )

    metrics[
        "Prediction Time (seconds)"
    ] = prediction_time

    metrics[
        "Samples per Second"
    ] = (

        len(
            y_test
        )

        /
        prediction_time
    )

    metrics[
        "Model"
    ] = name

    metrics[
        "Type"
    ] = "Classical"

    return (

        metrics,

        probabilities,

        predictions
    )


# ============================================================
# EVALUATE V3 MODELS
# ============================================================

def evaluate_v3_models(
    X_test_pca,
    y_test
):

    print(
        "\nPreparing Hybrid Quantum V3 features..."
    )

    artifacts = load_v3_artifacts()

    raw_v3_output = prepare_hybrid_features(
        X_test_pca,
        artifacts
    )

    models = {
        "Hybrid Quantum V3 Logistic": artifacts["hybrid_logistic"],
        "Hybrid Quantum V3 SVM": artifacts["hybrid_svm"]
    }

    expected_feature_counts = [
        int(model.n_features_in_)
        for model in models.values()
        if getattr(model, "n_features_in_", None) is not None
    ]

    expected_features = (
        expected_feature_counts[0]
        if expected_feature_counts
        else None
    )

    X_v3 = resolve_feature_matrix(
        raw_v3_output,
        expected_samples=len(y_test),
        expected_features=expected_features
    )

    print(
        "Resolved V3 Feature Shape:",
        X_v3.shape
    )

    results = {}

    for name, model in models.items():

        print(
            f"\nEvaluating {name}..."
        )

        X_model = validate_model_features(
            model,
            X_v3,
            name
        )

        print(
            "Model Input Shape:",
            X_model.shape
        )

        def prediction_function(
            current_model=model,
            current_X=X_model
        ):

            probabilities = get_probabilities(
                current_model,
                current_X
            )

            predictions = (
                probabilities >= 0.5
            ).astype(
                int
            )

            return (
                probabilities,
                predictions
            )

        prediction_time, output = benchmark_prediction(
            prediction_function
        )

        probabilities, predictions = output

        metrics = calculate_standardized_metrics(
            y_test,
            probabilities,
            predictions
        )

        metrics["Prediction Time (seconds)"] = prediction_time
        metrics["Samples per Second"] = (
            len(y_test) / prediction_time
            if prediction_time > 0
            else float("inf")
        )
        metrics["Model"] = name
        metrics["Type"] = "Hybrid Quantum"

        results[name] = (
            metrics,
            probabilities,
            predictions
        )

    return results

# ============================================================
# EVALUATE QUANTARA V4
# ============================================================

def evaluate_v4_model(
    X_test_pca,
    y_test
):

    print(
        "\nEvaluating QUANTARA V4..."
    )

    artifacts = (
        load_v4_artifacts()
    )

    X_quantum = (

        artifacts[
            "quantum_scaler"
        ].transform(
            X_test_pca
        )
    )

    X_classical = (
        X_test_pca
    )

    parameters = (
        artifacts[
            "parameters"
        ]
    )

    def prediction_function():

        probabilities, _, _ = (
            hybrid_forward(

                parameters,

                X_quantum,

                X_classical
            )
        )

        probabilities = (
            np.asarray(
                probabilities,
                dtype=float
            )
            .reshape(
                -1
            )
        )

        predictions = (

            probabilities >= 0.5

        ).astype(
            int
        )

        return (
            probabilities,
            predictions
        )

    prediction_time, output = (
        benchmark_prediction(
            prediction_function
        )
    )

    probabilities, predictions = output

    metrics = (
        calculate_standardized_metrics(

            y_test,

            probabilities,

            predictions
        )
    )

    metrics[
        "Prediction Time (seconds)"
    ] = prediction_time

    metrics[
        "Samples per Second"
    ] = (

        len(
            y_test
        )

        /
        prediction_time
    )

    metrics[
        "Model"
    ] = (
        "QUANTARA V4 Trainable Hybrid"
    )

    metrics[
        "Type"
    ] = (
        "Trainable Hybrid Quantum"
    )

    return (

        metrics,

        probabilities,

        predictions
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    prediction_records
):

    prediction_dataframe = pd.DataFrame(
        prediction_records
    )

    output_path = (

        RESULTS_DIR /
        "standardized_test_predictions.csv"
    )

    prediction_dataframe.to_csv(
        output_path,
        index=False
    )

    print(
        f"\nSaved: {output_path}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    results_dataframe
):

    csv_path = (

        RESULTS_DIR /
        "standardized_final_model_results.csv"
    )

    json_path = (

        RESULTS_DIR /
        "standardized_final_model_results.json"
    )

    results_dataframe.to_csv(
        csv_path,
        index=False
    )

    results_dict = (
        results_dataframe
        .replace(
            {
                np.nan:
                    None
            }
        )
        .to_dict(
            orient="records"
        )
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(

            results_dict,

            file,

            indent=4
        )

    print(
        f"\nSaved: {csv_path}"
    )

    print(
        f"Saved: {json_path}"
    )


# ============================================================
# GENERIC COMPARISON PLOT
# ============================================================

def create_comparison_plot(
    dataframe,
    metric,
    filename,
    title
):

    plot_data = (
        dataframe.sort_values(
            metric,
            ascending=False
        )
    )

    plt.figure(
        figsize=(
            12,
            7
        )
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
        metric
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
# COMPUTATIONAL TRADE-OFF PLOT
# ============================================================

def create_accuracy_speed_plot(
    dataframe
):

    plt.figure(
        figsize=(
            10,
            7
        )
    )

    plt.scatter(

        dataframe[
            "Prediction Time (seconds)"
        ],

        dataframe[
            "Accuracy"
        ],

        s=120
    )

    for _, row in (
        dataframe.iterrows()
    ):

        plt.annotate(

            row[
                "Model"
            ],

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
        "QUANTARA Accuracy vs Computational Time"
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    output_path = (

        FIGURES_DIR /
        "standardized_accuracy_vs_speed.png"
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
# CREATE FIGURES
# ============================================================

def create_figures(
    dataframe
):

    create_comparison_plot(

        dataframe,

        "Accuracy",

        "standardized_accuracy_comparison.png",

        "Standardized Accuracy Comparison"
    )

    create_comparison_plot(

        dataframe,

        "F1-score",

        "standardized_f1_comparison.png",

        "Standardized F1-score Comparison"
    )

    create_comparison_plot(

        dataframe,

        "ROC-AUC",

        "standardized_roc_auc_comparison.png",

        "Standardized ROC-AUC Comparison"
    )

    create_comparison_plot(

        dataframe,

        "MCC",

        "standardized_mcc_comparison.png",

        "Standardized MCC Comparison"
    )

    create_comparison_plot(

        dataframe,

        "Balanced Accuracy",

        "standardized_balanced_accuracy.png",

        "Standardized Balanced Accuracy Comparison"
    )

    create_comparison_plot(

        dataframe,

        "Specificity",

        "standardized_specificity.png",

        "Standardized Specificity Comparison"
    )

    create_accuracy_speed_plot(
        dataframe
    )


# ============================================================
# MAIN
# ============================================================

def run_standardized_evaluation():

    (
        X_test_scaled,
        X_test_pca,
        y_test
    ) = load_test_data()

    all_results = []

    prediction_records = []

    # --------------------------------------------------------
    # CLASSICAL MODELS
    # --------------------------------------------------------

    classical_models = (
        load_classical_models()
    )

    for name, model in (
        classical_models.items()
    ):

        (
            metrics,
            probabilities,
            predictions
        ) = (
            evaluate_classical_model(

                name,

                model,

                X_test_scaled,

                y_test
            )
        )

        all_results.append(
            metrics
        )

        for index in range(
            len(
                y_test
            )
        ):

            prediction_records.append(

                {

                    "Model":
                        name,

                    "Sample Index":
                        index,

                    "True Label":
                        int(
                            y_test[
                                index
                            ]
                        ),

                    "Probability":
                        float(
                            probabilities[
                                index
                            ]
                        ),

                    "Prediction":
                        int(
                            predictions[
                                index
                            ]
                        )
                }
            )

    # --------------------------------------------------------
    # HYBRID QUANTUM V3
    # --------------------------------------------------------

    v3_results = (
        evaluate_v3_models(

            X_test_pca,

            y_test
        )
    )

    for name, result in (
        v3_results.items()
    ):

        (
            metrics,
            probabilities,
            predictions
        ) = result

        all_results.append(
            metrics
        )

        for index in range(
            len(
                y_test
            )
        ):

            prediction_records.append(

                {

                    "Model":
                        name,

                    "Sample Index":
                        index,

                    "True Label":
                        int(
                            y_test[
                                index
                            ]
                        ),

                    "Probability":
                        float(
                            probabilities[
                                index
                            ]
                        ),

                    "Prediction":
                        int(
                            predictions[
                                index
                            ]
                        )
                }
            )

    # --------------------------------------------------------
    # QUANTARA V4
    # --------------------------------------------------------

    (
        v4_metrics,
        v4_probabilities,
        v4_predictions
    ) = (
        evaluate_v4_model(

            X_test_pca,

            y_test
        )
    )

    all_results.append(
        v4_metrics
    )

    for index in range(
        len(
            y_test
        )
    ):

        prediction_records.append(

            {

                "Model":
                    "QUANTARA V4 Trainable Hybrid",

                "Sample Index":
                    index,

                "True Label":
                    int(
                        y_test[
                            index
                        ]
                    ),

                "Probability":
                    float(
                        v4_probabilities[
                            index
                        ]
                    ),

                "Prediction":
                    int(
                        v4_predictions[
                            index
                        ]
                    )
            }
        )

    # --------------------------------------------------------
    # FINAL DATAFRAME
    # --------------------------------------------------------

    results_dataframe = (
        pd.DataFrame(
            all_results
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

    results_dataframe[
        "Model"
    ] = pd.Categorical(

        results_dataframe[
            "Model"
        ],

        categories=
        preferred_order,

        ordered=True
    )

    results_dataframe = (
        results_dataframe
        .sort_values(
            "Model"
        )
        .reset_index(
            drop=True
        )
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_results(
        results_dataframe
    )

    save_predictions(
        prediction_records
    )

    # --------------------------------------------------------
    # FIGURES
    # --------------------------------------------------------

    print(
        "\nGenerating standardized figures..."
    )

    create_figures(
        results_dataframe
    )

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

    print(
        "\n" +
        "=" * 75
    )

    print(
        "STANDARDIZED FINAL RESULTS"
    )

    print(
        "=" * 75
    )

    display_columns = [

        "Model",

        "Type",

        "Accuracy",

        "Precision",

        "Recall",

        "F1-score",

        "ROC-AUC",

        "Balanced Accuracy",

        "MCC",

        "Sensitivity",

        "Specificity",

        "Prediction Time (seconds)",

        "Samples per Second"
    ]

    print(

        results_dataframe[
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
        "QUANTARA STANDARDIZED "
        "FINAL EVALUATION COMPLETED"
    )

    print(
        "=" * 75
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    run_standardized_evaluation()
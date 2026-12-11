from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# ORIGINAL BIOMEDICAL FEATURE NAMES
# Breast Cancer Wisconsin Diagnostic Dataset
# ============================================================

FEATURE_NAMES = [

    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",

    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",

    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension"

]


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    X_train = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_train_scaled.csv"
    )

    X_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "X_test_scaled.csv"
    )

    y_test = pd.read_csv(
        PROCESSED_DATA_DIR /
        "y_test.csv"
    ).squeeze("columns")


    # --------------------------------------------------------
    # RESTORE ORIGINAL FEATURE NAMES
    # --------------------------------------------------------

    if X_train.shape[1] != len(FEATURE_NAMES):

        raise ValueError(

            "Feature count mismatch.\n"
            f"Expected: {len(FEATURE_NAMES)}\n"
            f"Found: {X_train.shape[1]}"
        )


    X_train.columns = FEATURE_NAMES

    X_test.columns = FEATURE_NAMES


    return (
        X_train,
        X_test,
        y_test
    )


# ============================================================
# LOAD BEST CLASSICAL MODEL
# ============================================================

def load_model():

    model_path = (
        MODELS_DIR /
        "logistic_regression.joblib"
    )


    if not model_path.exists():

        raise FileNotFoundError(

            "\nLogistic Regression model not found.\n"
            f"Expected path:\n{model_path}"
        )


    model = joblib.load(
        model_path
    )


    return model


# ============================================================
# MAIN EXPLAINABILITY PIPELINE
# ============================================================

def run_explainability():

    print("=" * 65)

    print(
        "QUANTARA - BIOMEDICAL MODEL EXPLAINABILITY"
    )

    print("=" * 65)


    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    (
        X_train,
        X_test,
        y_test
    ) = load_data()


    print(
        "\nProcessed biomedical data loaded."
    )


    print(
        f"Training Shape: {X_train.shape}"
    )


    print(
        f"Testing Shape : {X_test.shape}"
    )


    print(
        "\nOriginal biomedical feature names restored."
    )


    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    model = load_model()


    print(
        "Best classical Logistic Regression model "
        "loaded successfully."
    )


    # --------------------------------------------------------
    # INITIALIZE SHAP
    # --------------------------------------------------------

    print(
        "\nInitializing SHAP Linear Explainer..."
    )


    explainer = shap.LinearExplainer(
        model,
        X_train
    )


    # --------------------------------------------------------
    # CALCULATE SHAP VALUES
    # --------------------------------------------------------

    print(
        "Calculating SHAP values..."
    )


    shap_values = explainer(
        X_test
    )


    print(
        "SHAP values calculated successfully."
    )


    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    mean_abs_shap = (

        np.abs(
            shap_values.values
        )
        .mean(
            axis=0
        )

    )


    importance_df = pd.DataFrame({

        "Feature":
            FEATURE_NAMES,

        "Mean_Absolute_SHAP":
            mean_abs_shap

    })


    importance_df = (

        importance_df
        .sort_values(

            by="Mean_Absolute_SHAP",

            ascending=False

        )
        .reset_index(
            drop=True
        )

    )


    # --------------------------------------------------------
    # SAVE FEATURE IMPORTANCE
    # --------------------------------------------------------

    importance_path = (

        RESULTS_DIR /
        "shap_feature_importance.csv"

    )


    importance_df.to_csv(

        importance_path,

        index=False

    )


    # ========================================================
    # SHAP BAR PLOT
    # ========================================================

    print(
        "\nGenerating SHAP feature importance plot..."
    )


    shap.plots.bar(

        shap_values,

        max_display=15,

        show=False

    )


    plt.title(
        "QUANTARA - SHAP Feature Importance"
    )


    plt.tight_layout()


    bar_plot_path = (

        RESULTS_DIR /
        "shap_feature_importance.png"

    )


    plt.savefig(

        bar_plot_path,

        dpi=300,

        bbox_inches="tight"

    )


    plt.close()


    # ========================================================
    # SHAP BEESWARM PLOT
    # ========================================================

    print(
        "Generating SHAP summary plot..."
    )


    shap.plots.beeswarm(

        shap_values,

        max_display=15,

        show=False

    )


    plt.title(
        "QUANTARA - SHAP Summary Plot"
    )


    plt.tight_layout()


    summary_plot_path = (

        RESULTS_DIR /
        "shap_summary_plot.png"

    )


    plt.savefig(

        summary_plot_path,

        dpi=300,

        bbox_inches="tight"

    )


    plt.close()


    # ========================================================
    # TOP 10 BIOMEDICAL FEATURES
    # ========================================================

    print(
        "\nTOP 10 MOST IMPORTANT BIOMEDICAL FEATURES"
    )


    print(
        "-" * 65
    )


    print(

        importance_df
        .head(10)
        .to_string(
            index=False
        )

    )


    # ========================================================
    # INDIVIDUAL PREDICTION EXPLANATION
    # ========================================================

    sample_index = 0


    print(
        "\nGenerating individual prediction explanation..."
    )


    shap.plots.waterfall(

        shap_values[
            sample_index
        ],

        max_display=15,

        show=False

    )


    plt.title(
        "QUANTARA - Individual Patient Prediction Explanation"
    )


    plt.tight_layout()


    sample_plot_path = (

        RESULTS_DIR /
        "shap_individual_prediction.png"

    )


    plt.savefig(

        sample_plot_path,

        dpi=300,

        bbox_inches="tight"

    )


    plt.close()


    # ========================================================
    # EXPLAINABILITY SUMMARY
    # ========================================================

    summary = pd.DataFrame({

        "Metric": [

            "Model",

            "Explained Samples",

            "Total Biomedical Features",

            "Most Important Feature",

            "Top 5 Features"

        ],

        "Value": [

            "Classical Logistic Regression",

            len(X_test),

            X_test.shape[1],

            importance_df.iloc[0]["Feature"],

            ", ".join(

                importance_df
                .head(5)["Feature"]
                .tolist()

            )

        ]

    })


    summary_path = (

        RESULTS_DIR /
        "explainability_summary.csv"

    )


    summary.to_csv(

        summary_path,

        index=False

    )


    # ========================================================
    # COMPLETION
    # ========================================================

    print(
        "\n" + "=" * 65
    )


    print(
        "EXPLAINABILITY ANALYSIS COMPLETED SUCCESSFULLY"
    )


    print(
        "=" * 65
    )


    print(
        "\nResults Generated:"
    )


    print(
        f"• {importance_path}"
    )


    print(
        f"• {bar_plot_path}"
    )


    print(
        f"• {summary_plot_path}"
    )


    print(
        f"• {sample_plot_path}"
    )


    print(
        f"• {summary_path}"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    run_explainability()
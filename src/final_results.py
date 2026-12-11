# =====================================================================
# QUANTARA - FINAL RESULTS CONSOLIDATION AND VISUALIZATION
# =====================================================================

import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# =====================================================================
# PROJECT PATHS
# =====================================================================

BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = BASE_DIR / "results"

BENCHMARK_FILE = RESULTS_DIR / "model_benchmark_comparison.csv"
CLINICAL_FILE = RESULTS_DIR / "clinical_model_evaluation.csv"

FINAL_RESULTS_CSV = RESULTS_DIR / "final_results_summary.csv"
FINAL_RESULTS_JSON = RESULTS_DIR / "final_results_summary.json"

ACCURACY_PLOT = RESULTS_DIR / "final_accuracy_comparison.png"
ROC_PLOT = RESULTS_DIR / "final_roc_auc_comparison.png"
CLINICAL_PLOT = RESULTS_DIR / "final_clinical_comparison.png"


# =====================================================================
# HEADER
# =====================================================================

def print_header():

    print("=" * 70)
    print("QUANTARA - FINAL RESULTS CONSOLIDATION")
    print("=" * 70)


# =====================================================================
# LOAD MODEL BENCHMARK RESULTS
# =====================================================================

def load_benchmark_results():

    print("\nLoading model benchmarking results...")

    if not BENCHMARK_FILE.exists():

        raise FileNotFoundError(
            f"Benchmark file not found:\n{BENCHMARK_FILE}"
        )

    benchmark_df = pd.read_csv(BENCHMARK_FILE)

    print("Model benchmarking results loaded successfully.")

    return benchmark_df


# =====================================================================
# LOAD CLINICAL RESULTS
# =====================================================================

def load_clinical_results():

    print("\nLoading clinical evaluation results...")

    if not CLINICAL_FILE.exists():

        raise FileNotFoundError(
            f"Clinical evaluation file not found:\n{CLINICAL_FILE}"
        )

    clinical_df = pd.read_csv(CLINICAL_FILE)

    print("Clinical evaluation results loaded successfully.")

    return clinical_df


# =====================================================================
# STANDARDIZE BENCHMARK COLUMN NAMES
# =====================================================================

def standardize_benchmark_columns(df):

    df = df.copy()

    df.columns = [
        column.strip().lower().replace(" ", "_").replace("-", "_")
        for column in df.columns
    ]

    return df


# =====================================================================
# STANDARDIZE CLINICAL COLUMN NAMES
# =====================================================================

def standardize_clinical_columns(df):

    df = df.copy()

    df.columns = [
        column.strip().lower().replace(" ", "_").replace("-", "_")
        for column in df.columns
    ]

    return df


# =====================================================================
# GENERATE FINAL BENCHMARK TABLE
# =====================================================================

def generate_final_summary(benchmark_df):

    print("\nGenerating consolidated model summary...")

    summary_columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    available_columns = [
        column
        for column in summary_columns
        if column in benchmark_df.columns
    ]

    final_df = benchmark_df[available_columns].copy()

    # Convert metrics to percentage format only for display/export
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]

    for column in metric_columns:

        if column in final_df.columns:

            final_df[column] = pd.to_numeric(
                final_df[column],
                errors="coerce"
            )

    final_df = final_df.sort_values(
        by="accuracy",
        ascending=False
    )

    final_df = final_df.reset_index(drop=True)

    print("Final model summary generated successfully.")

    return final_df


# =====================================================================
# PRINT FINAL MODEL RANKING
# =====================================================================

def print_model_ranking(final_df):

    print("\n" + "=" * 70)
    print("FINAL MODEL RANKING")
    print("=" * 70)

    ranking_df = final_df.copy()

    ranking_df.index = ranking_df.index + 1

    print(ranking_df.to_string())


# =====================================================================
# IDENTIFY BEST MODELS
# =====================================================================

def identify_best_models(final_df):

    best_overall = final_df.loc[
        final_df["accuracy"].idxmax()
    ]

    quantum_models = final_df[
        final_df["model"].str.contains(
            "Quantum|Hybrid",
            case=False,
            na=False
        )
    ]

    best_quantum = quantum_models.loc[
        quantum_models["accuracy"].idxmax()
    ]

    print("\n" + "=" * 70)
    print("BEST MODEL SUMMARY")
    print("=" * 70)

    print(
        f"\nBest Overall Model: "
        f"{best_overall['model']}"
    )

    print(
        f"Accuracy: "
        f"{best_overall['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC : "
        f"{best_overall['roc_auc']:.4f}"
    )

    print(
        f"\nBest Quantum/Hybrid Model: "
        f"{best_quantum['model']}"
    )

    print(
        f"Accuracy: "
        f"{best_quantum['accuracy']:.4f}"
    )

    print(
        f"ROC-AUC : "
        f"{best_quantum['roc_auc']:.4f}"
    )

    return best_overall, best_quantum


# =====================================================================
# ACCURACY COMPARISON PLOT
# =====================================================================

def create_accuracy_plot(final_df):

    print("\nGenerating final accuracy comparison plot...")

    plot_df = final_df.sort_values(
        by="accuracy",
        ascending=True
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        plot_df["model"],
        plot_df["accuracy"]
    )

    plt.xlabel("Accuracy")

    plt.ylabel("Model")

    plt.title(
        "QUANTARA: Final Model Accuracy Comparison"
    )

    plt.xlim(
        0,
        1.05
    )

    for index, value in enumerate(
        plot_df["accuracy"]
    ):

        plt.text(
            value + 0.01,
            index,
            f"{value:.4f}",
            va="center"
        )

    plt.tight_layout()

    plt.savefig(
        ACCURACY_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Accuracy comparison saved:\n"
        f"{ACCURACY_PLOT}"
    )


# =====================================================================
# ROC-AUC COMPARISON PLOT
# =====================================================================

def create_roc_plot(final_df):

    print("\nGenerating final ROC-AUC comparison plot...")

    plot_df = final_df.sort_values(
        by="roc_auc",
        ascending=True
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        plot_df["model"],
        plot_df["roc_auc"]
    )

    plt.xlabel("ROC-AUC")

    plt.ylabel("Model")

    plt.title(
        "QUANTARA: Final Model ROC-AUC Comparison"
    )

    plt.xlim(
        0,
        1.05
    )

    for index, value in enumerate(
        plot_df["roc_auc"]
    ):

        plt.text(
            value + 0.01,
            index,
            f"{value:.4f}",
            va="center"
        )

    plt.tight_layout()

    plt.savefig(
        ROC_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"ROC-AUC comparison saved:\n"
        f"{ROC_PLOT}"
    )


# =====================================================================
# CLINICAL METRIC COMPARISON
# =====================================================================

def create_clinical_plot(clinical_df):

    print("\nGenerating clinical model comparison plot...")

    metric_columns = [
        "accuracy",
        "sensitivity",
        "specificity",
        "f1_score",
        "balanced_accuracy",
        "roc_auc"
    ]

    available_metrics = [
        metric
        for metric in metric_columns
        if metric in clinical_df.columns
    ]

    plot_df = clinical_df[
        ["model"] + available_metrics
    ].copy()

    plot_df = plot_df.set_index("model")

    plot_df = plot_df.T

    plt.figure(figsize=(12, 7))

    plot_df.plot(
        kind="bar",
        figsize=(12, 7)
    )

    plt.xlabel("Clinical Metric")

    plt.ylabel("Score")

    plt.title(
        "QUANTARA: Clinical Performance Comparison"
    )

    plt.ylim(
        0,
        1.05
    )

    plt.xticks(
        rotation=45,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        CLINICAL_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Clinical comparison saved:\n"
        f"{CLINICAL_PLOT}"
    )


# =====================================================================
# CREATE JSON SUMMARY
# =====================================================================

def save_json_summary(
    final_df,
    best_overall,
    best_quantum
):

    print("\nSaving final JSON summary...")

    summary = {

        "project": "QUANTARA",

        "best_overall_model": {
            "model": str(
                best_overall["model"]
            ),
            "accuracy": float(
                best_overall["accuracy"]
            ),
            "roc_auc": float(
                best_overall["roc_auc"]
            )
        },

        "best_quantum_hybrid_model": {
            "model": str(
                best_quantum["model"]
            ),
            "accuracy": float(
                best_quantum["accuracy"]
            ),
            "roc_auc": float(
                best_quantum["roc_auc"]
            )
        },

        "all_models": final_df.to_dict(
            orient="records"
        )
    }

    with open(
        FINAL_RESULTS_JSON,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    print(
        f"JSON summary saved:\n"
        f"{FINAL_RESULTS_JSON}"
    )


# =====================================================================
# MAIN PIPELINE
# =====================================================================

def run_final_results():

    print_header()

    RESULTS_DIR.mkdir(
        exist_ok=True
    )

    # --------------------------------------------------------------
    # LOAD RESULTS
    # --------------------------------------------------------------

    benchmark_df = load_benchmark_results()

    clinical_df = load_clinical_results()

    # --------------------------------------------------------------
    # STANDARDIZE COLUMNS
    # --------------------------------------------------------------

    benchmark_df = standardize_benchmark_columns(
        benchmark_df
    )

    clinical_df = standardize_clinical_columns(
        clinical_df
    )

    # --------------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------------

    final_df = generate_final_summary(
        benchmark_df
    )

    # --------------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------------

    final_df.to_csv(
        FINAL_RESULTS_CSV,
        index=False
    )

    print(
        f"\nFinal results CSV saved:\n"
        f"{FINAL_RESULTS_CSV}"
    )

    # --------------------------------------------------------------
    # PRINT RANKING
    # --------------------------------------------------------------

    print_model_ranking(
        final_df
    )

    # --------------------------------------------------------------
    # IDENTIFY BEST MODELS
    # --------------------------------------------------------------

    best_overall, best_quantum = (
        identify_best_models(
            final_df
        )
    )

    # --------------------------------------------------------------
    # VISUALIZATIONS
    # --------------------------------------------------------------

    create_accuracy_plot(
        final_df
    )

    create_roc_plot(
        final_df
    )

    create_clinical_plot(
        clinical_df
    )

    # --------------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------------

    save_json_summary(
        final_df,
        best_overall,
        best_quantum
    )

    # --------------------------------------------------------------
    # FINAL MESSAGE
    # --------------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL QUANTARA REPORTING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nGenerated Final Outputs:")

    print(
        f"\n• {FINAL_RESULTS_CSV}"
    )

    print(
        f"• {FINAL_RESULTS_JSON}"
    )

    print(
        f"• {ACCURACY_PLOT}"
    )

    print(
        f"• {ROC_PLOT}"
    )

    print(
        f"• {CLINICAL_PLOT}"
    )

    print("\nQUANTARA Research Workflow Status: COMPLETE")


# =====================================================================
# EXECUTION
# =====================================================================

if __name__ == "__main__":

    run_final_results()
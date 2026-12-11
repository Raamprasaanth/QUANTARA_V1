from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# BENCHMARK RESULTS
# ============================================================

benchmark_results = {

    "Classical Logistic Regression": {
        "accuracy": 0.9825,
        "precision": 0.9861,
        "recall": 0.9861,
        "f1_score": 0.9861,
        "roc_auc": 0.9954
    },

    "Classical SVM": {
        "accuracy": 0.9825,
        "precision": 0.9861,
        "recall": 0.9861,
        "f1_score": 0.9861,
        "roc_auc": 0.9950
    },

    "Random Forest": {
        "accuracy": 0.9474,
        "precision": 0.9583,
        "recall": 0.9583,
        "f1_score": 0.9583,
        "roc_auc": 0.9937
    },

    "Quantum VQC v1": {
        "accuracy": 0.6228,
        "precision": 0.6986,
        "recall": 0.7083,
        "f1_score": 0.7034,
        "roc_auc": 0.5701
    },

    "Hybrid Quantum V2": {
        "accuracy": 0.7456,
        "precision": 0.7590,
        "recall": 0.8750,
        "f1_score": 0.8129,
        "roc_auc": 0.7655
    },

    "Hybrid Quantum V3": {
        "accuracy": 0.9561,
        "precision": 0.9467,
        "recall": 0.9861,
        "f1_score": 0.9660,
        "roc_auc": 0.9894
    }
}


# ============================================================
# CREATE DATAFRAME
# ============================================================

df = pd.DataFrame(benchmark_results).T

df.index.name = "Model"

df = df.reset_index()


# ============================================================
# SAVE BENCHMARK TABLE
# ============================================================

csv_path = RESULTS_DIR / "model_benchmark_comparison.csv"

df.to_csv(
    csv_path,
    index=False
)


# ============================================================
# SAVE JSON
# ============================================================

json_path = RESULTS_DIR / "model_benchmark_comparison.json"

df.to_json(
    json_path,
    orient="records",
    indent=4
)


# ============================================================
# PRINT TABLE
# ============================================================

print("=" * 70)
print("QUANTARA - MODEL BENCHMARKING")
print("=" * 70)

print(
    df.to_string(
        index=False
    )
)


# ============================================================
# ACCURACY COMPARISON CHART
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.bar(
    df["Model"],
    df["accuracy"]
)

plt.title(
    "Model Accuracy Comparison"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Accuracy"
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.ylim(
    0,
    1.05
)

plt.tight_layout()

accuracy_path = (
    RESULTS_DIR /
    "accuracy_comparison.png"
)

plt.savefig(
    accuracy_path,
    dpi=300
)

plt.close()


# ============================================================
# MULTI-METRIC COMPARISON
# ============================================================

metrics = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]


df_plot = df.set_index(
    "Model"
)[metrics]


ax = df_plot.plot(
    kind="bar",
    figsize=(14, 7)
)

plt.title(
    "QUANTARA Model Performance Benchmark"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "Score"
)

plt.ylim(
    0,
    1.05
)

plt.xticks(
    rotation=25,
    ha="right"
)

plt.legend(
    title="Metrics"
)

plt.tight_layout()

metrics_path = (
    RESULTS_DIR /
    "model_metrics_comparison.png"
)

plt.savefig(
    metrics_path,
    dpi=300
)

plt.close()


# ============================================================
# SUMMARY
# ============================================================

best_model = df.loc[
    df["accuracy"].idxmax()
]

best_quantum_model = df[
    df["Model"].str.contains(
        "Quantum"
    )
].loc[
    lambda x: x["accuracy"].idxmax()
]


print("\n" + "=" * 70)

print(
    "BENCHMARK SUMMARY"
)

print("=" * 70)

print(
    f"\nBest Overall Model: "
    f"{best_model['Model']}"
)

print(
    f"Accuracy: "
    f"{best_model['accuracy']:.4f}"
)

print(
    f"\nBest Quantum-Hybrid Model: "
    f"{best_quantum_model['Model']}"
)

print(
    f"Accuracy: "
    f"{best_quantum_model['accuracy']:.4f}"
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
    f"• {accuracy_path}"
)

print(
    f"• {metrics_path}"
)

print("\n" + "=" * 70)
print(
    "MODEL BENCHMARKING COMPLETED SUCCESSFULLY"
)
print("=" * 70)
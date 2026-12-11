from pathlib import Path
import json

import pandas as pd
from sklearn.datasets import load_breast_cancer


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
METADATA_DIR = PROJECT_ROOT / "data" / "metadata"


def create_directories():
    """Create required directories if they do not exist."""

    RAW_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


def collect_breast_cancer_data():
    """
    Load the Breast Cancer Wisconsin Diagnostic Dataset
    from scikit-learn and save the raw dataset and metadata.
    """

    # Create directories
    create_directories()

    print("=" * 65)
    print("QUANTARA - BIOMEDICAL DATA COLLECTION")
    print("=" * 65)

    # --------------------------------------------------------
    # LOAD DATASET
    # --------------------------------------------------------

    dataset = load_breast_cancer()

    print("\nDataset loaded successfully.")

    # --------------------------------------------------------
    # CREATE FEATURE DATAFRAME
    # --------------------------------------------------------

    features = pd.DataFrame(
        dataset.data,
        columns=dataset.feature_names
    )

    # --------------------------------------------------------
    # CREATE TARGET COLUMN
    # --------------------------------------------------------

    target = pd.Series(
        dataset.target,
        name="target"
    )

    # --------------------------------------------------------
    # COMBINE FEATURES + TARGET
    # --------------------------------------------------------

    df = pd.concat(
        [features, target],
        axis=1
    )

    # --------------------------------------------------------
    # SAVE RAW DATA
    # --------------------------------------------------------

    raw_data_path = (
        RAW_DATA_DIR /
        "breast_cancer_raw.csv"
    )

    df.to_csv(
        raw_data_path,
        index=False
    )

    # --------------------------------------------------------
    # CREATE METADATA
    # --------------------------------------------------------

    class_distribution = (
        df["target"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    metadata = {

        "dataset_name":
            "Breast Cancer Wisconsin Diagnostic Dataset",

        "source":
            "scikit-learn",

        "total_samples":
            int(df.shape[0]),

        "total_features":
            int(features.shape[1]),

        "target_column":
            "target",

        "target_classes": {
            str(index): str(class_name)
            for index, class_name
            in enumerate(dataset.target_names)
        },

        "class_distribution": {
            str(key): int(value)
            for key, value
            in class_distribution.items()
        },

        "feature_names":
            dataset.feature_names.tolist()
    }

    metadata_path = (
        METADATA_DIR /
        "breast_cancer_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # --------------------------------------------------------
    # DISPLAY SUMMARY
    # --------------------------------------------------------

    print("\nDATASET SUMMARY")
    print("-" * 65)

    print(
        f"Dataset Name : "
        f"{metadata['dataset_name']}"
    )

    print(
        f"Total Samples: "
        f"{metadata['total_samples']}"
    )

    print(
        f"Total Features: "
        f"{metadata['total_features']}"
    )

    print(
        f"Target Classes: "
        f"{metadata['target_classes']}"
    )

    print(
        f"Class Distribution: "
        f"{metadata['class_distribution']}"
    )

    print("\nDATA INGESTION COMPLETED SUCCESSFULLY")

    print(
        f"\nRaw Dataset Saved To:\n"
        f"{raw_data_path}"
    )

    print(
        f"\nMetadata Saved To:\n"
        f"{metadata_path}"
    )

    print("=" * 65)

    return df


if __name__ == "__main__":

    collect_breast_cancer_data()
from pathlib import Path
import json

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast_cancer_raw.csv"
)

METADATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "metadata"
    / "breast_cancer_metadata.json"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():
    """Load the raw dataset and metadata."""

    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Raw dataset not found:\n{RAW_DATA_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file not found:\n{METADATA_PATH}"
        )

    df = pd.read_csv(RAW_DATA_PATH)

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    return df, metadata


# ============================================================
# SCHEMA VALIDATION
# ============================================================

def validate_schema(df, metadata):
    """Check whether dataset columns match metadata."""

    expected_features = metadata["feature_names"]
    target_column = metadata["target_column"]

    expected_columns = (
        expected_features +
        [target_column]
    )

    actual_columns = df.columns.tolist()

    return actual_columns == expected_columns


# ============================================================
# MISSING VALUES CHECK
# ============================================================

def check_missing_values(df):
    """Check total missing values."""

    missing_per_column = df.isnull().sum()

    total_missing = int(
        missing_per_column.sum()
    )

    return total_missing, missing_per_column


# ============================================================
# DUPLICATE CHECK
# ============================================================

def check_duplicates(df):
    """Check duplicate rows."""

    return int(
        df.duplicated().sum()
    )


# ============================================================
# DATA TYPE CHECK
# ============================================================

def check_data_types(df):
    """Return data types of all columns."""

    return df.dtypes.astype(str)


# ============================================================
# CLASS DISTRIBUTION CHECK
# ============================================================

def check_class_distribution(
    df,
    target_column
):
    """Check distribution of target classes."""

    distribution = (
        df[target_column]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {
        str(key): int(value)
        for key, value
        in distribution.items()
    }


# ============================================================
# MAIN VALIDATION PIPELINE
# ============================================================

def validate_dataset():

    print("=" * 65)
    print("QUANTARA - BIOMEDICAL DATA VALIDATION")
    print("=" * 65)

    # Load data
    df, metadata = load_data()

    print("\nRaw dataset loaded successfully.")

    # --------------------------------------------------------
    # 1. SCHEMA VALIDATION
    # --------------------------------------------------------

    schema_valid = validate_schema(
        df,
        metadata
    )

    print("\n1. SCHEMA VALIDATION")
    print("-" * 65)

    if schema_valid:
        print("Status: PASSED")
        print("Dataset schema matches metadata.")
    else:
        print("Status: FAILED")
        print("Dataset columns do not match metadata.")

    # --------------------------------------------------------
    # 2. MISSING VALUE CHECK
    # --------------------------------------------------------

    total_missing, missing_per_column = (
        check_missing_values(df)
    )

    print("\n2. MISSING VALUE CHECK")
    print("-" * 65)

    print(
        f"Total Missing Values: "
        f"{total_missing}"
    )

    if total_missing == 0:
        print("Status: PASSED")

    else:
        print("Status: WARNING")

        print("\nColumns with missing values:")

        print(
            missing_per_column[
                missing_per_column > 0
            ]
        )

    # --------------------------------------------------------
    # 3. DUPLICATE CHECK
    # --------------------------------------------------------

    duplicate_count = check_duplicates(df)

    print("\n3. DUPLICATE CHECK")
    print("-" * 65)

    print(
        f"Duplicate Rows: "
        f"{duplicate_count}"
    )

    if duplicate_count == 0:
        print("Status: PASSED")
    else:
        print("Status: WARNING")

    # --------------------------------------------------------
    # 4. DATA TYPE CHECK
    # --------------------------------------------------------

    data_types = check_data_types(df)

    print("\n4. DATA TYPE CHECK")
    print("-" * 65)

    print(data_types)

    # --------------------------------------------------------
    # 5. CLASS DISTRIBUTION CHECK
    # --------------------------------------------------------

    target_column = metadata[
        "target_column"
    ]

    class_distribution = (
        check_class_distribution(
            df,
            target_column
        )
    )

    print("\n5. CLASS DISTRIBUTION CHECK")
    print("-" * 65)

    print(
        f"Class Distribution: "
        f"{class_distribution}"
    )

    # --------------------------------------------------------
    # FINAL STATUS
    # --------------------------------------------------------

    validation_passed = (
        schema_valid
        and total_missing == 0
    )

    print("\n" + "=" * 65)

    if validation_passed:
        print(
            "DATA VALIDATION COMPLETED SUCCESSFULLY"
        )
    else:
        print(
            "DATA VALIDATION COMPLETED WITH WARNINGS"
        )

    print("=" * 65)

    return {
        "schema_valid": schema_valid,
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_count,
        "class_distribution": class_distribution,
        "validation_passed": validation_passed
    }


# ============================================================
# RUN SCRIPT
# ============================================================

if __name__ == "__main__":
    validate_dataset()
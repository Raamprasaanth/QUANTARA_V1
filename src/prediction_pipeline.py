"""
QUANTARA - FINAL BIOMEDICAL PREDICTION PIPELINE

This pipeline:
1. Loads trained classical models
2. Loads the StandardScaler
3. Automatically detects scaler feature schema
4. Automatically detects model feature schema
5. Accepts biomedical input
6. Performs feature validation
7. Generates predictions and probabilities
8. Creates ensemble predictions
9. Saves prediction reports

Dataset:
Breast Cancer Wisconsin Diagnostic Dataset

Target Mapping:
0 -> Malignant
1 -> Benign
"""

import json
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd


# ================================================================
# PROJECT PATH CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_METADATA = PROJECT_ROOT / "data" / "metadata"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# MODEL PATHS
# ================================================================

MODEL_PATHS = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "SVM": MODELS_DIR / "svm.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
}

SCALER_PATH = MODELS_DIR / "standard_scaler.joblib"


# ================================================================
# CLASS LABELS
# ================================================================

CLASS_LABELS = {
    0: "Malignant",
    1: "Benign"
}


# ================================================================
# LOAD MODELS
# ================================================================

def load_models():
    """
    Load all trained classical machine learning models.
    """

    models = {}

    print("\nLoading trained models...")

    for model_name, model_path in MODEL_PATHS.items():

        if not model_path.exists():
            print(f"WARNING: Model not found: {model_path}")
            continue

        model = joblib.load(model_path)

        models[model_name] = model

        print(f"Loaded: {model_name}")

    return models


# ================================================================
# LOAD SCALER
# ================================================================

def load_scaler():
    """
    Load the StandardScaler used during preprocessing.
    """

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"Scaler not found:\n{SCALER_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)

    print("StandardScaler loaded successfully.")

    return scaler


# ================================================================
# LOAD FEATURE NAMES
# ================================================================

def load_feature_names(scaler):
    """
    Determine the biomedical feature names expected by the scaler.

    Priority:
    1. scaler.feature_names_in_
    2. raw dataset columns
    """

    if hasattr(scaler, "feature_names_in_"):

        feature_names = list(
            scaler.feature_names_in_
        )

        return feature_names

    raw_data_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "breast_cancer_raw.csv"
    )

    if raw_data_path.exists():

        raw_data = pd.read_csv(raw_data_path)

        feature_names = [
            column
            for column in raw_data.columns
            if column != "target"
        ]

        return feature_names

    raise ValueError(
        "Unable to determine biomedical feature names."
    )


# ================================================================
# VALIDATE BIOMEDICAL INPUT
# ================================================================

def validate_patient_input(
    patient_data,
    expected_features
):
    """
    Validate patient biomedical data.

    Ensures:
    - Input is a DataFrame
    - All expected features exist
    - Feature order is correct
    - Values are numeric
    - No missing values
    """

    # ------------------------------------------------------------
    # Convert dictionary to DataFrame
    # ------------------------------------------------------------

    if isinstance(patient_data, dict):

        patient_data = pd.DataFrame(
            [patient_data]
        )

    # ------------------------------------------------------------
    # Convert NumPy array to DataFrame
    # ------------------------------------------------------------

    elif isinstance(patient_data, np.ndarray):

        if patient_data.ndim == 1:

            patient_data = patient_data.reshape(
                1,
                -1
            )

        patient_data = pd.DataFrame(
            patient_data,
            columns=expected_features
        )

    # ------------------------------------------------------------
    # Ensure DataFrame
    # ------------------------------------------------------------

    if not isinstance(
        patient_data,
        pd.DataFrame
    ):

        raise TypeError(
            "Patient data must be a dictionary, "
            "NumPy array, or pandas DataFrame."
        )

    # ------------------------------------------------------------
    # Check missing features
    # ------------------------------------------------------------

    missing_features = [

        feature
        for feature in expected_features

        if feature not in patient_data.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing biomedical features:\n"
            + "\n".join(missing_features)
        )

    # ------------------------------------------------------------
    # Select exact feature order
    # ------------------------------------------------------------

    patient_data = patient_data[
        expected_features
    ].copy()

    # ------------------------------------------------------------
    # Convert to numeric
    # ------------------------------------------------------------

    for column in patient_data.columns:

        patient_data[column] = pd.to_numeric(
            patient_data[column],
            errors="coerce"
        )

    # ------------------------------------------------------------
    # Missing value check
    # ------------------------------------------------------------

    if patient_data.isnull().values.any():

        missing_columns = patient_data.columns[
            patient_data.isnull().any()
        ].tolist()

        raise ValueError(
            "Missing or invalid numeric values found "
            f"in features:\n{missing_columns}"
        )

    return patient_data


# ================================================================
# PREPARE MODEL INPUT
# ================================================================

def prepare_model_input(
    patient_data,
    scaler,
    model
):
    """
    Prepare biomedical patient data for a trained model.

    Handles schema mismatch automatically:

    Input Schema:
        Original biomedical names

    Example:
        mean radius
        mean texture
        ...

    Scaler Schema:
        Original biomedical names

    Model Schema:
        0
        1
        2
        ...
        29
    """

    # ------------------------------------------------------------
    # STEP 1
    # Get exact scaler feature schema
    # ------------------------------------------------------------

    if hasattr(
        scaler,
        "feature_names_in_"
    ):

        scaler_features = list(
            scaler.feature_names_in_
        )

    else:

        scaler_features = list(
            patient_data.columns
        )

    # ------------------------------------------------------------
    # STEP 2
    # Ensure correct feature order
    # ------------------------------------------------------------

    X_input = patient_data[
        scaler_features
    ].copy()

    # ------------------------------------------------------------
    # STEP 3
    # Scale biomedical features
    # ------------------------------------------------------------

    X_scaled_array = scaler.transform(
        X_input
    )

    # ------------------------------------------------------------
    # STEP 4
    # Determine model feature schema
    # ------------------------------------------------------------

    if hasattr(
        model,
        "feature_names_in_"
    ):

        model_features = list(
            model.feature_names_in_
        )

    else:

        model_features = [

            str(index)

            for index in range(
                X_scaled_array.shape[1]
            )
        ]

    # ------------------------------------------------------------
    # STEP 5
    # Validate feature count
    # ------------------------------------------------------------

    if len(model_features) != X_scaled_array.shape[1]:

        raise ValueError(
            "Feature count mismatch between "
            "scaled data and trained model."
        )

    # ------------------------------------------------------------
    # STEP 6
    # Create model-ready DataFrame
    # ------------------------------------------------------------

    X_model = pd.DataFrame(
        X_scaled_array,
        columns=model_features,
        index=patient_data.index
    )

    return X_model


# ================================================================
# GET CLASS PROBABILITIES
# ================================================================

def get_class_probabilities(
    model,
    X_model
):
    """
    Extract malignant and benign probabilities
    from a trained classifier.
    """

    if not hasattr(
        model,
        "predict_proba"
    ):

        raise AttributeError(
            "Model does not support probability prediction."
        )

    probabilities = model.predict_proba(
        X_model
    )[0]

    model_classes = model.classes_

    probability_map = {

        int(class_label): float(probability)

        for class_label, probability

        in zip(
            model_classes,
            probabilities
        )
    }

    malignant_probability = probability_map.get(
        0,
        0.0
    )

    benign_probability = probability_map.get(
        1,
        0.0
    )

    return {
        "Malignant": malignant_probability,
        "Benign": benign_probability
    }


# ================================================================
# PREDICT USING SINGLE MODEL
# ================================================================

def predict_single_model(
    model_name,
    model,
    X_model
):
    """
    Generate prediction using one model.
    """

    prediction = int(
        model.predict(
            X_model
        )[0]
    )

    probabilities = get_class_probabilities(
        model,
        X_model
    )

    predicted_label = CLASS_LABELS[
        prediction
    ]

    confidence = max(
        probabilities.values()
    )

    return {

        "model": model_name,

        "prediction_code": prediction,

        "prediction": predicted_label,

        "confidence": float(
            confidence
        ),

        "malignant_probability":
            float(
                probabilities[
                    "Malignant"
                ]
            ),

        "benign_probability":
            float(
                probabilities[
                    "Benign"
                ]
            )
    }


# ================================================================
# ENSEMBLE PREDICTION
# ================================================================

def calculate_ensemble_prediction(
    prediction_results
):
    """
    Generate an average-probability ensemble
    from all available models.
    """

    if not prediction_results:

        return None

    malignant_probabilities = [

        result[
            "malignant_probability"
        ]

        for result

        in prediction_results.values()
    ]

    benign_probabilities = [

        result[
            "benign_probability"
        ]

        for result

        in prediction_results.values()
    ]

    average_malignant = float(
        np.mean(
            malignant_probabilities
        )
    )

    average_benign = float(
        np.mean(
            benign_probabilities
        )
    )

    if average_malignant >= average_benign:

        prediction_code = 0

        prediction_label = "Malignant"

        confidence = average_malignant

    else:

        prediction_code = 1

        prediction_label = "Benign"

        confidence = average_benign

    return {

        "model":
            "Ensemble Average",

        "prediction_code":
            prediction_code,

        "prediction":
            prediction_label,

        "confidence":
            float(confidence),

        "malignant_probability":
            average_malignant,

        "benign_probability":
            average_benign
    }


# ================================================================
# MAIN PREDICTION FUNCTION
# ================================================================

def predict_patient(
    patient_data
):
    """
    Complete QUANTARA prediction pipeline.

    Parameters
    ----------
    patient_data:
        Dictionary,
        pandas DataFrame,
        or NumPy array

    Returns
    -------
    Dictionary containing predictions
    from all models.
    """

    # ------------------------------------------------------------
    # Load scaler
    # ------------------------------------------------------------

    scaler = load_scaler()

    # ------------------------------------------------------------
    # Load biomedical feature names
    # ------------------------------------------------------------

    expected_features = load_feature_names(
        scaler
    )

    # ------------------------------------------------------------
    # Validate patient input
    # ------------------------------------------------------------

    X_input = validate_patient_input(
        patient_data,
        expected_features
    )

    # ------------------------------------------------------------
    # Load models
    # ------------------------------------------------------------

    models = load_models()

    if not models:

        raise RuntimeError(
            "No trained models were found."
        )

    # ------------------------------------------------------------
    # Store predictions
    # ------------------------------------------------------------

    prediction_results = {}

    # ------------------------------------------------------------
    # Predict with each model
    # ------------------------------------------------------------

    for model_name, model in models.items():

        X_model = prepare_model_input(
            patient_data=X_input,
            scaler=scaler,
            model=model
        )

        result = predict_single_model(
            model_name=model_name,
            model=model,
            X_model=X_model
        )

        prediction_results[
            model_name
        ] = result

    # ------------------------------------------------------------
    # Ensemble prediction
    # ------------------------------------------------------------

    ensemble_result = (
        calculate_ensemble_prediction(
            prediction_results
        )
    )

    # ------------------------------------------------------------
    # Final output
    # ------------------------------------------------------------

    output = {

        "timestamp":
            datetime.now().isoformat(),

        "total_models":
            len(
                prediction_results
            ),

        "model_predictions":
            prediction_results,

        "ensemble_prediction":
            ensemble_result
    }

    return output


# ================================================================
# PRINT RESULTS
# ================================================================

def print_prediction_results(
    results
):
    """
    Print prediction results in console.
    """

    print(
        "\nPredictions:"
    )

    print(
        "-" * 65
    )

    for (
        model_name,
        result

    ) in results[
        "model_predictions"
    ].items():

        print(
            f"\nModel      : "
            f"{model_name}"
        )

        print(
            f"Prediction : "
            f"{result['prediction']}"
        )

        print(
            f"Confidence : "
            f"{result['confidence']:.4f}"
        )

        print(
            f"Malignant P: "
            f"{result['malignant_probability']:.4f}"
        )

        print(
            f"Benign P   : "
            f"{result['benign_probability']:.4f}"
        )

    # ------------------------------------------------------------
    # Ensemble
    # ------------------------------------------------------------

    ensemble = results.get(
        "ensemble_prediction"
    )

    if ensemble:

        print(
            "\n" + "=" * 65
        )

        print(
            "ENSEMBLE PREDICTION"
        )

        print(
            "=" * 65
        )

        print(
            f"\nPrediction : "
            f"{ensemble['prediction']}"
        )

        print(
            f"Confidence : "
            f"{ensemble['confidence']:.4f}"
        )

        print(
            f"Malignant P: "
            f"{ensemble['malignant_probability']:.4f}"
        )

        print(
            f"Benign P   : "
            f"{ensemble['benign_probability']:.4f}"
        )


# ================================================================
# SAVE PREDICTION REPORT
# ================================================================

def save_prediction_report(
    results
):
    """
    Save prediction results as JSON.
    """

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    report_path = (
        RESULTS_DIR
        / f"prediction_report_{timestamp}.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    return report_path


# ================================================================
# LOAD TEST SAMPLE
# ================================================================

def load_test_sample():
    """
    Load one real biomedical test sample
    for pipeline validation.
    """

    X_test_path = (
        DATA_PROCESSED
        / "X_test_scaled.csv"
    )

    y_test_path = (
        DATA_PROCESSED
        / "y_test.csv"
    )

    raw_path = (
        PROJECT_ROOT
        / "data"
        / "raw"
        / "breast_cancer_raw.csv"
    )

    # ------------------------------------------------------------
    # Load raw dataset
    # ------------------------------------------------------------

    if not raw_path.exists():

        raise FileNotFoundError(
            f"Raw dataset not found:\n{raw_path}"
        )

    raw_data = pd.read_csv(
        raw_path
    )

    # ------------------------------------------------------------
    # Use first malignant sample
    # ------------------------------------------------------------

    sample = raw_data[
        raw_data["target"] == 0
    ].iloc[
        [0]
    ]

    actual_target = int(
        sample["target"].iloc[0]
    )

    sample_features = sample.drop(
        columns=["target"]
    )

    return (
        sample_features,
        actual_target
    )


# ================================================================
# TEST PREDICTION PIPELINE
# ================================================================

def test_prediction_pipeline():

    print(
        "=" * 65
    )

    print(
        "QUANTARA - FINAL PREDICTION PIPELINE"
    )

    print(
        "=" * 65
    )

    print(
        "\nTesting with one real biomedical sample..."
    )

    # ------------------------------------------------------------
    # Load sample
    # ------------------------------------------------------------

    (
        patient_data,
        actual_target

    ) = load_test_sample()

    actual_class = CLASS_LABELS[
        actual_target
    ]

    print(
        f"Actual Class: "
        f"{actual_class}"
    )

    # ------------------------------------------------------------
    # Run prediction
    # ------------------------------------------------------------

    results = predict_patient(
        patient_data
    )

    # ------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------

    print_prediction_results(
        results
    )

    # ------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------

    report_path = save_prediction_report(
        results
    )

    print(
        "\n" + "=" * 65
    )

    print(
        "PREDICTION PIPELINE TEST "
        "COMPLETED SUCCESSFULLY"
    )

    print(
        "=" * 65
    )

    print(
        "\nPrediction Report Saved:"
    )

    print(
        report_path
    )


# ================================================================
# PROGRAM ENTRY POINT
# ================================================================

if __name__ == "__main__":

    test_prediction_pipeline()
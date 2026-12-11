import streamlit as st
import pandas as pd
import numpy as np
import sys
import json
import joblib
from pathlib import Path

# ============================================================
# QUANTARA
# Hybrid Quantum-Classical Intelligence for Biomedical Research
# ============================================================

st.set_page_config(
    page_title="QUANTARA | Hybrid Quantum Intelligence",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent

# make `src` (V4 inference, PathQ) and sibling modules importable
for _p in (str(ROOT_DIR), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

LOGO_CANDIDATES = [
    APP_DIR / "quantara_logo.png",
    APP_DIR / "logo.png",
    APP_DIR / "assets" / "quantara_logo.png",
    ROOT_DIR / "assets" / "quantara_logo.png",
    ROOT_DIR / "quantara_logo.png",
]

N_QUBITS = 4


# ============================================================
# HELPERS
# ============================================================

def find_logo():
    for path in LOGO_CANDIDATES:
        if path.exists():
            return path
    return None


LOGO_PATH = find_logo()


@st.cache_data
def load_csv_file(path_string):
    path = Path(path_string)
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception:
        pass
    return None


def safe_load_joblib(path):
    try:
        if path.exists():
            return joblib.load(path)
    except Exception as error:
        return error
    return None


def diagnosis_label(value):
    """
    QUANTARA uses the standard WDBC convention:
    0 = Malignant
    1 = Benign
    """
    try:
        value = int(value)
    except Exception:
        return str(value)

    return "Malignant" if value == 0 else "Benign"


def get_probability_columns(model, probabilities):
    classes = list(model.classes_)
    malignant_index = classes.index(0) if 0 in classes else 0
    benign_index = classes.index(1) if 1 in classes else 1

    return (
        probabilities[:, malignant_index],
        probabilities[:, benign_index],
    )


# ============================================================
# PAGE STYLE
# ============================================================

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(circle at 15% 8%, rgba(0, 217, 255, 0.09), transparent 28%),
        radial-gradient(circle at 88% 12%, rgba(145, 82, 255, 0.11), transparent 30%),
        linear-gradient(135deg, #030611 0%, #071224 52%, #060817 100%);
    color: #edf7ff;
}

.block-container {
    max-width: 1480px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #07111f, #030611);
    border-right: 1px solid rgba(0, 229, 255, 0.16);
}

.hero {
    padding: 2.8rem;
    border-radius: 26px;
    background: linear-gradient(135deg, rgba(15, 31, 63, 0.96), rgba(5, 10, 28, 0.97));
    border: 1px solid rgba(0, 229, 255, 0.25);
    box-shadow: 0 0 45px rgba(0, 229, 255, 0.07);
    margin-bottom: 1.8rem;
}

.hero-title {
    font-size: 3.8rem;
    font-weight: 850;
    letter-spacing: 0.07em;
    background: linear-gradient(90deg, #00e5ff, #8d7cff, #e236cf);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    font-size: 1.08rem;
    color: #adc3d8;
    line-height: 1.8;
    max-width: 900px;
}

.section-title {
    font-size: 2rem;
    font-weight: 750;
    margin: 0.7rem 0 1.2rem 0;
    color: #edf8ff;
}

.card {
    background: linear-gradient(145deg, rgba(16, 29, 58, 0.95), rgba(7, 13, 31, 0.98));
    border: 1px solid rgba(104, 206, 255, 0.18);
    border-radius: 18px;
    padding: 1.45rem;
    min-height: 165px;
    margin-bottom: 1rem;
}

.quantum-card {
    background: linear-gradient(145deg, rgba(73, 35, 135, 0.45), rgba(7, 14, 34, 0.98));
    border: 1px solid rgba(151, 99, 255, 0.48);
    border-radius: 18px;
    padding: 1.45rem;
    min-height: 165px;
    margin-bottom: 1rem;
}

.metric-label {
    font-size: 0.76rem;
    letter-spacing: 0.11em;
    color: #8ca7bf;
}

.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: #00e5ff;
    margin-top: 0.35rem;
}

.metric-sub {
    color: #9db4c8;
    margin-top: 0.4rem;
}

.prediction-card {
    background: linear-gradient(135deg, rgba(19, 39, 72, 0.98), rgba(12, 18, 42, 0.98));
    border: 1px solid rgba(0, 229, 255, 0.35);
    border-radius: 22px;
    padding: 1.5rem;
    margin: 1rem 0;
}

.arch-row {
    display: flex;
    align-items: stretch;
    justify-content: center;
    gap: 10px;
    margin: 1.5rem 0 2rem 0;
}

.arch-node {
    flex: 1;
    min-width: 120px;
    padding: 1rem;
    border-radius: 16px;
    background: linear-gradient(145deg, rgba(18, 31, 61, 0.95), rgba(7, 13, 30, 0.95));
    border: 1px solid rgba(0, 229, 255, 0.20);
    text-align: center;
}

.arch-node.quantum {
    background: linear-gradient(145deg, rgba(75, 35, 140, 0.50), rgba(8, 14, 35, 0.96));
    border-color: rgba(156, 103, 255, 0.55);
}

.arch-icon {
    font-size: 2rem;
    margin-bottom: 0.45rem;
}

.arch-title {
    font-weight: 700;
    color: #eefaff;
}

.arch-text {
    color: #91a9c0;
    font-size: 0.78rem;
    margin-top: 0.45rem;
    line-height: 1.45;
}

.arch-arrow {
    display: flex;
    align-items: center;
    color: #00e5ff;
    font-size: 1.5rem;
    font-weight: 800;
}

.footer-box {
    margin-top: 3rem;
    padding: 1.8rem;
    border-radius: 18px;
    background: rgba(7, 14, 32, 0.9);
    border: 1px solid rgba(0, 229, 255, 0.14);
    text-align: center;
    color: #9fb6ca;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD RESULT FILES
# ============================================================

final_results = load_csv_file(RESULTS_DIR / "final_results_summary.csv")
benchmark_results = load_csv_file(RESULTS_DIR / "computational_benchmark_results.csv")
clinical_results = load_csv_file(RESULTS_DIR / "clinical_model_evaluation.csv")
hybrid_results = load_csv_file(RESULTS_DIR / "hybrid_quantum_v3_evaluation.csv")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    if LOGO_PATH:
        st.image(str(LOGO_PATH), use_container_width=True)
    else:
        st.title("⚛️ QUANTARA")
        st.caption("Hybrid Quantum Intelligence")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Home",
            "Architecture",
            "Model Performance",
            "Quantum Intelligence",
            "Computational Benchmark",
            "Explainability",
            "Disease Prediction",
            "PathQ Omics Lab",
            "Clinical Safety Audit",
            "Ownership",
        ],
    )

    st.divider()
    st.caption("Biomedical AI Research Platform")
    st.caption("Hybrid Quantum-Classical ML")


# ============================================================
# RESULT VISUALIZATION HELPERS
# ============================================================

def show_image(filename, title=None):
    path = RESULTS_DIR / filename
    if path.exists():
        if title:
            st.subheader(title)
        st.image(str(path), use_container_width=True)


def value_from_dataframe(df, keyword, possible_columns, default):
    if df is None:
        return default

    model_column = None
    for candidate in ["model", "Model"]:
        if candidate in df.columns:
            model_column = candidate
            break

    if model_column is None:
        return default

    rows = df[df[model_column].astype(str).str.contains(keyword, case=False, na=False)]

    if rows.empty:
        return default

    for column in possible_columns:
        if column in rows.columns:
            try:
                value = float(rows.iloc[0][column])
                return f"{value * 100:.2f}%"
            except Exception:
                pass

    return default


# ============================================================
# HOME
# ============================================================

if page == "Home":

    left, right = st.columns([1, 3])

    with left:
        if LOGO_PATH:
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown("# ⚛️")

    with right:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">QUANTARA</div>
            <div class="hero-subtitle">
                A Hybrid Quantum-Classical Machine Learning Platform for
                Biomedical Disease Detection. QUANTARA integrates classical
                preprocessing, dimensionality reduction, quantum-enhanced
                feature transformation and hybrid machine learning.
            </div>
        </div>
        """, unsafe_allow_html=True)

    classical_acc = value_from_dataframe(
        final_results,
        "Classical Logistic",
        ["accuracy", "Accuracy"],
        "98.25%",
    )

    hybrid_acc = value_from_dataframe(
        hybrid_results,
        "Hybrid Logistic",
        ["accuracy", "Accuracy"],
        "96.49%",
    )

    st.markdown('<div class="section-title">Research Platform Overview</div>', unsafe_allow_html=True)

    cards = [
        ("BEST CLASSICAL ACCURACY", classical_acc, "Classical Logistic Regression"),
        ("HYBRID QUANTUM ACCURACY", hybrid_acc, "Hybrid Quantum V3"),
        ("BEST CLINICAL ROC-AUC", "99.54%", "Classical Logistic Regression"),
        ("BIOMEDICAL SAMPLES", "569", "Diagnostic dataset"),
    ]

    columns = st.columns(4)

    for column, card in zip(columns, cards):
        with column:
            st.markdown(
                f"""
                <div class="card">
                    <div class="metric-label">{card[0]}</div>
                    <div class="metric-value">{card[1]}</div>
                    <div class="metric-sub">{card[2]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-title">QUANTARA Intelligence Layers</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>🧠 Classical Intelligence</h3>
            Logistic Regression, SVM and Random Forest provide strong
            biomedical baseline models for performance comparison.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="quantum-card">
            <h3>⚛️ Quantum Intelligence</h3>
            PCA-reduced biomedical features are angle encoded and processed
            through entangled quantum layers to generate quantum features.
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="card">
            <h3>🔗 Hybrid Fusion</h3>
            Classical PCA features and quantum-derived features are fused
            into an 8-dimensional representation for hybrid prediction.
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# ARCHITECTURE
# ============================================================

elif page == "Architecture":

    st.markdown('<div class="section-title">Hybrid Quantum-Classical Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
    QUANTARA processes biomedical input through classical preprocessing and
    dimensionality reduction before generating quantum-enhanced features.
    Both information streams are fused for hybrid classification.
    """)

    st.markdown("""
    <div class="arch-row">
        <div class="arch-node">
            <div class="arch-icon">🧬</div>
            <div class="arch-title">Biomedical Data</div>
            <div class="arch-text">30 diagnostic features</div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-node">
            <div class="arch-icon">⚙️</div>
            <div class="arch-title">Standardization</div>
            <div class="arch-text">Classical feature scaling</div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-node">
            <div class="arch-icon">📉</div>
            <div class="arch-title">PCA</div>
            <div class="arch-text">30 features → 4 components</div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-node quantum">
            <div class="arch-icon">⚛️</div>
            <div class="arch-title">Quantum Mapping</div>
            <div class="arch-text">Angle encoding + entanglement</div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-node quantum">
            <div class="arch-icon">🔗</div>
            <div class="arch-title">Feature Fusion</div>
            <div class="arch-text">4 PCA + 4 quantum features</div>
        </div>
        <div class="arch-arrow">→</div>
        <div class="arch-node">
            <div class="arch-icon">🩺</div>
            <div class="arch-title">Prediction</div>
            <div class="arch-text">Classical and hybrid diagnosis</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.markdown('<div class="section-title">Model Performance Comparison</div>', unsafe_allow_html=True)

    if final_results is not None:
        st.dataframe(final_results, use_container_width=True, hide_index=True)

        model_column = "model" if "model" in final_results.columns else "Model"

        if model_column in final_results.columns:
            indexed = final_results.set_index(model_column)

            for metric, label in [
                ("accuracy", "Accuracy"),
                ("precision", "Precision"),
                ("recall", "Recall"),
                ("f1_score", "F1 Score"),
                ("roc_auc", "ROC-AUC"),
            ]:
                if metric in indexed.columns:
                    st.subheader(label)
                    st.bar_chart(indexed[metric])
    else:
        st.warning("final_results_summary.csv was not found.")

    show_image("final_accuracy_comparison.png", "Final Accuracy Comparison")
    show_image("final_roc_auc_comparison.png", "Final ROC-AUC Comparison")


# ============================================================
# QUANTUM INTELLIGENCE
# ============================================================

elif page == "Quantum Intelligence":

    st.markdown('<div class="section-title">⚛️ Hybrid Quantum Intelligence</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        <div class="quantum-card">
            <h3>Quantum Feature Extraction</h3>
            Four PCA components are scaled to the interval required for
            quantum angle encoding. A four-qubit circuit applies
            StronglyEntanglingLayers and returns Pauli-Z expectation values.
            <br><br>
            <b>4 PCA Features → 4 Quantum Features</b>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="quantum-card">
            <h3>Hybrid Feature Fusion</h3>
            The original four PCA components are concatenated with four
            quantum expectation values and standardized before classification.
            <br><br>
            <b>4 Classical + 4 Quantum = 8 Hybrid Features</b>
        </div>
        """, unsafe_allow_html=True)

    if hybrid_results is not None:
        st.subheader("Hybrid Quantum V3 Evaluation")
        st.dataframe(hybrid_results, use_container_width=True, hide_index=True)

    show_image("hybrid_quantum_v3_roc_comparison.png", "Hybrid Quantum ROC Comparison")
    show_image("hybrid_quantum_v3_logistic_confusion_matrix.png", "Hybrid Logistic Confusion Matrix")
    show_image("hybrid_quantum_v3_svm_confusion_matrix.png", "Hybrid Quantum SVM Confusion Matrix")


# ============================================================
# COMPUTATIONAL BENCHMARK
# ============================================================

elif page == "Computational Benchmark":

    st.markdown('<div class="section-title">⚡ Computational Efficiency Benchmark</div>', unsafe_allow_html=True)

    if benchmark_results is not None:
        st.dataframe(benchmark_results, use_container_width=True, hide_index=True)

        model_column = "Model" if "Model" in benchmark_results.columns else "model"

        if model_column in benchmark_results.columns:
            indexed = benchmark_results.set_index(model_column)

            for metric in [
                "Prediction Time (seconds)",
                "Samples per Second",
                "Accuracy",
            ]:
                if metric in indexed.columns:
                    st.subheader(metric)
                    st.bar_chart(indexed[metric])
    else:
        st.warning("computational_benchmark_results.csv was not found.")

    show_image("computational_prediction_time_comparison.png", "Prediction Time Comparison")
    show_image("computational_throughput_comparison.png", "Throughput Comparison")
    show_image("computational_accuracy_vs_time.png", "Accuracy vs Computational Cost")


# ============================================================
# EXPLAINABILITY
# ============================================================

elif page == "Explainability":

    st.markdown('<div class="section-title">🔍 Explainable Biomedical Intelligence</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="card">
            <h3>📊 Performance Transparency</h3>
            Accuracy, precision, recall, F1 score and ROC-AUC provide
            model-level interpretation.
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="card">
            <h3>🩺 Clinical Evaluation</h3>
            Sensitivity, specificity, PPV, NPV, balanced accuracy and MCC
            support clinically relevant evaluation.
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="quantum-card">
            <h3>⚛️ Hybrid Transparency</h3>
            QUANTARA explicitly separates classical PCA features, quantum
            expectation features and fused hybrid features.
        </div>
        """, unsafe_allow_html=True)

    if clinical_results is not None:
        st.subheader("Clinical Model Evaluation")
        st.dataframe(clinical_results, use_container_width=True, hide_index=True)

    show_image("final_clinical_comparison.png", "Clinical Model Comparison")

    st.info(
        "QUANTARA is a biomedical AI research prototype. It is not an "
        "autonomous clinical diagnostic system."
    )


# ============================================================
# DISEASE PREDICTION
# ============================================================

elif page == "Disease Prediction":

    st.markdown('<div class="section-title">🩺 Live Biomedical Disease Prediction</div>', unsafe_allow_html=True)

    st.write(
        "Upload biomedical samples containing the same 30 input features "
        "used to train QUANTARA. Hybrid Quantum V3 prediction is executed "
        "directly using the saved PCA, quantum scaler, quantum weights, "
        "fused scaler and trained hybrid models."
    )

    model_choice = st.selectbox(
        "Select prediction model",
        [
            "Hybrid Quantum V3",
            "QUANTARA V4 Trainable Hybrid",
            "Classical Logistic Regression",
            "Classical + Hybrid Comparison",
            "All Models (Classical + V3 + V4)",
        ],
    )

    _template = ROOT_DIR / "data" / "samples" / "sample_input_template.csv"
    if _template.exists():
        st.download_button(
            "Download sample CSV template (30 features)",
            data=_template.read_bytes(),
            file_name="quantara_sample_input_template.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader(
        "Upload a CSV containing biomedical features",
        type=["csv"],
    )

    if uploaded_file is not None:

        try:
            input_df = pd.read_csv(uploaded_file)

            st.subheader("Input Preview")
            st.dataframe(input_df.head(), use_container_width=True)

            if st.button("Run Prediction", type="primary"):

                # ====================================================
                # LOAD ARTIFACTS
                # ====================================================

                with st.spinner("Loading trained QUANTARA artifacts..."):

                    standard_scaler = safe_load_joblib(
                        MODELS_DIR / "standard_scaler.joblib"
                    )

                    pca_model = safe_load_joblib(
                        MODELS_DIR / "pca_4_components.joblib"
                    )

                    classical_model = safe_load_joblib(
                        MODELS_DIR / "logistic_regression.joblib"
                    )

                    quantum_angle_scaler = safe_load_joblib(
                        MODELS_DIR / "v3_quantum_angle_scaler.joblib"
                    )

                    fused_feature_scaler = safe_load_joblib(
                        MODELS_DIR / "v3_fused_feature_scaler.joblib"
                    )

                    hybrid_logistic = safe_load_joblib(
                        MODELS_DIR / "v3_hybrid_logistic.joblib"
                    )

                    hybrid_svm = safe_load_joblib(
                        MODELS_DIR / "v3_hybrid_svm.joblib"
                    )

                    quantum_weights_path = MODELS_DIR / "v3_quantum_weights.npy"

                    quantum_weights = (
                        np.load(quantum_weights_path)
                        if quantum_weights_path.exists()
                        else None
                    )

                # ====================================================
                # VALIDATE INPUT
                # ====================================================

                required_scaler = standard_scaler

                if required_scaler is None or isinstance(required_scaler, Exception):
                    st.error("standard_scaler.joblib could not be loaded.")
                    st.stop()

                expected_feature_count = getattr(
                    required_scaler,
                    "n_features_in_",
                    30,
                )

                if input_df.shape[1] != expected_feature_count:
                    st.error(
                        f"Invalid feature count. QUANTARA expects "
                        f"{expected_feature_count} biomedical features, "
                        f"but the uploaded CSV contains {input_df.shape[1]} columns."
                    )
                    st.stop()

                # Match the exact feature order used during training.
                if hasattr(required_scaler, "feature_names_in_"):
                    expected_columns = list(required_scaler.feature_names_in_)

                    missing_columns = [
                        column
                        for column in expected_columns
                        if column not in input_df.columns
                    ]

                    if missing_columns:
                        st.error(
                            "The uploaded CSV is missing required feature names. "
                            "Use the QUANTARA sample CSV template."
                        )
                        st.write("Missing columns:", missing_columns)
                        st.stop()

                    input_df = input_df[expected_columns]

                X_raw = input_df.apply(
                    pd.to_numeric,
                    errors="coerce",
                )

                if X_raw.isnull().values.any():
                    st.error(
                        "The CSV contains missing or non-numeric values. "
                        "All biomedical features must be numeric."
                    )
                    st.stop()

                # ====================================================
                # CLASSICAL PREDICTION
                # ====================================================

                classical_output = None

                if model_choice in [
                    "Classical Logistic Regression",
                    "Classical + Hybrid Comparison",
                    "All Models (Classical + V3 + V4)",
                ]:

                    if classical_model is None or isinstance(classical_model, Exception):
                        st.error("Classical Logistic Regression model could not be loaded.")
                        st.stop()

                    X_scaled = standard_scaler.transform(X_raw)
                    classical_predictions = classical_model.predict(X_scaled)
                    classical_probabilities = classical_model.predict_proba(X_scaled)

                    malignant_p, benign_p = get_probability_columns(
                        classical_model,
                        classical_probabilities,
                    )

                    classical_output = pd.DataFrame({
                        "Prediction": [
                            diagnosis_label(value)
                            for value in classical_predictions
                        ],
                        "Malignant Probability": malignant_p,
                        "Benign Probability": benign_p,
                        "Confidence": np.maximum(
                            malignant_p,
                            benign_p,
                        ),
                    })

                # ====================================================
                # HYBRID QUANTUM V3 PREDICTION
                # ====================================================

                hybrid_output = None

                if model_choice in [
                    "Hybrid Quantum V3",
                    "Classical + Hybrid Comparison",
                    "All Models (Classical + V3 + V4)",
                ]:

                    missing_artifacts = []

                    artifact_status = {
                        "pca_4_components.joblib": pca_model,
                        "v3_quantum_angle_scaler.joblib": quantum_angle_scaler,
                        "v3_fused_feature_scaler.joblib": fused_feature_scaler,
                        "v3_hybrid_logistic.joblib": hybrid_logistic,
                        "v3_hybrid_svm.joblib": hybrid_svm,
                    }

                    for artifact_name, artifact in artifact_status.items():
                        if artifact is None or isinstance(artifact, Exception):
                            missing_artifacts.append(artifact_name)

                    if quantum_weights is None:
                        missing_artifacts.append("v3_quantum_weights.npy")

                    if missing_artifacts:
                        st.error(
                            "Hybrid Quantum V3 artifacts are missing or could not be loaded."
                        )
                        st.write(missing_artifacts)
                        st.stop()

                    try:
                        import pennylane as qml
                    except ImportError:
                        st.error(
                            "PennyLane is required for live Hybrid Quantum prediction."
                        )
                        st.code("pip install pennylane")
                        st.stop()

                    # Step 1: Classical scaling
                    X_scaled = standard_scaler.transform(X_raw)

                    # Step 2: PCA reduction from 30 to 4 components
                    X_pca = pca_model.transform(X_scaled)

                    # Step 3: Scale PCA components to [-pi, pi]
                    X_quantum_input = quantum_angle_scaler.transform(X_pca)

                    # Step 4: Quantum circuit
                    dev = qml.device(
                        "default.qubit",
                        wires=N_QUBITS,
                    )

                    @qml.qnode(dev)
                    def quantum_feature_map(features, weights):
                        qml.AngleEmbedding(
                            features,
                            wires=range(N_QUBITS),
                            rotation="Y",
                        )

                        qml.StronglyEntanglingLayers(
                            weights,
                            wires=range(N_QUBITS),
                        )

                        return [
                            qml.expval(qml.PauliZ(i))
                            for i in range(N_QUBITS)
                        ]

                    quantum_features = []

                    with st.spinner(
                        "⚛️ Executing Hybrid Quantum V3 feature extraction..."
                    ):
                        for sample in X_quantum_input:
                            result = quantum_feature_map(
                                sample,
                                quantum_weights,
                            )

                            quantum_features.append(
                                [float(value) for value in result]
                            )

                    X_quantum = np.asarray(quantum_features)

                    # Step 5: Fuse 4 PCA + 4 quantum features
                    X_fused = np.concatenate(
                        [X_pca, X_quantum],
                        axis=1,
                    )

                    # Step 6: Standardize fused features
                    X_hybrid = fused_feature_scaler.transform(X_fused)

                    # Step 7: Hybrid Logistic
                    logistic_predictions = hybrid_logistic.predict(X_hybrid)
                    logistic_probabilities = hybrid_logistic.predict_proba(X_hybrid)

                    log_malignant, log_benign = get_probability_columns(
                        hybrid_logistic,
                        logistic_probabilities,
                    )

                    # Step 8: Hybrid Quantum SVM
                    svm_predictions = hybrid_svm.predict(X_hybrid)
                    svm_probabilities = hybrid_svm.predict_proba(X_hybrid)

                    svm_malignant, svm_benign = get_probability_columns(
                        hybrid_svm,
                        svm_probabilities,
                    )

                    # Ensemble average
                    ensemble_malignant = (
                        log_malignant + svm_malignant
                    ) / 2.0

                    ensemble_benign = (
                        log_benign + svm_benign
                    ) / 2.0

                    ensemble_prediction = np.where(
                        ensemble_malignant >= ensemble_benign,
                        "Malignant",
                        "Benign",
                    )

                    hybrid_output = pd.DataFrame({
                        "Hybrid Logistic Prediction": [
                            diagnosis_label(value)
                            for value in logistic_predictions
                        ],
                        "Hybrid Logistic Malignant P": log_malignant,
                        "Hybrid Logistic Benign P": log_benign,
                        "Hybrid SVM Prediction": [
                            diagnosis_label(value)
                            for value in svm_predictions
                        ],
                        "Hybrid SVM Malignant P": svm_malignant,
                        "Hybrid SVM Benign P": svm_benign,
                        "Final Ensemble Prediction": ensemble_prediction,
                        "Ensemble Malignant P": ensemble_malignant,
                        "Ensemble Benign P": ensemble_benign,
                        "Final Confidence": np.maximum(
                            ensemble_malignant,
                            ensemble_benign,
                        ),
                    })

                # ====================================================
                # QUANTARA V4 TRAINABLE HYBRID PREDICTION
                # ====================================================

                v4_output = None
                v4_result = None

                if model_choice in [
                    "QUANTARA V4 Trainable Hybrid",
                    "All Models (Classical + V3 + V4)",
                ]:
                    from src.v4_inference import predict as v4_predict

                    with st.spinner("Running QUANTARA V4 (4-qubit trainable circuit)..."):
                        v4_result = v4_predict(X_raw)

                    v4_output = pd.DataFrame({
                        "V4 Prediction": np.where(
                            v4_result["label"] == 0, "Malignant", "Benign"
                        ),
                        "Malignant Probability": v4_result["p_malignant"],
                        "Benign Probability": v4_result["p_benign"],
                        "Confidence": np.maximum(
                            v4_result["p_malignant"],
                            v4_result["p_benign"],
                        ),
                    })

                # ====================================================
                # DISPLAY RESULTS
                # ====================================================

                st.success("QUANTARA prediction completed successfully.")

                if classical_output is not None:

                    st.markdown("### 🧠 Classical Logistic Regression")

                    first = classical_output.iloc[0]

                    m1, m2, m3 = st.columns(3)

                    m1.metric(
                        "Prediction",
                        first["Prediction"],
                    )

                    m2.metric(
                        "Confidence",
                        f"{first['Confidence'] * 100:.2f}%",
                    )

                    m3.metric(
                        "Malignant Probability",
                        f"{first['Malignant Probability'] * 100:.2f}%",
                    )

                    st.dataframe(
                        classical_output,
                        use_container_width=True,
                    )

                if hybrid_output is not None:

                    st.markdown("### ⚛️ Hybrid Quantum V3 Live Prediction")

                    first = hybrid_output.iloc[0]

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric(
                        "Final Prediction",
                        first["Final Ensemble Prediction"],
                    )

                    m2.metric(
                        "Ensemble Confidence",
                        f"{first['Final Confidence'] * 100:.2f}%",
                    )

                    m3.metric(
                        "Hybrid Logistic",
                        first["Hybrid Logistic Prediction"],
                    )

                    m4.metric(
                        "Hybrid Quantum SVM",
                        first["Hybrid SVM Prediction"],
                    )

                    st.dataframe(
                        hybrid_output,
                        use_container_width=True,
                    )

                    csv_data = hybrid_output.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="quantara_hybrid_prediction_results.csv",
                        mime="text/csv",
                    )

                if v4_output is not None:

                    st.markdown("### ⚛️ QUANTARA V4 Trainable Hybrid (4-qubit)")

                    first = v4_output.iloc[0]

                    m1, m2, m3 = st.columns(3)
                    m1.metric("V4 Prediction", first["V4 Prediction"])
                    m2.metric("Confidence", f"{first['Confidence'] * 100:.2f}%")
                    m3.metric(
                        "Malignant Probability",
                        f"{first['Malignant Probability'] * 100:.2f}%",
                    )

                    st.dataframe(v4_output, use_container_width=True)

                    st.caption(
                        "Quantum read-out <Z> per qubit for the first sample "
                        "(these 4 numbers are fused with the 4 PCA features)."
                    )
                    st.bar_chart(
                        pd.DataFrame(
                            v4_result["quantum_features"][0],
                            index=[f"qubit {i}" for i in range(4)],
                            columns=["<Z>"],
                        ),
                        height=220,
                    )

                    st.warning(
                        "Audit note: on the held-out test set V4 missed 3 of 42 malignant "
                        "cases (malignant sensitivity 92.9%) vs 1 of 42 for classical "
                        "Logistic Regression (97.6%). See the *Clinical Safety Audit* page. "
                        "Decision-support research software - not a diagnostic device."
                    )

                    st.download_button(
                        "Download V4 Prediction Results",
                        data=v4_output.to_csv(index=False).encode("utf-8"),
                        file_name="quantara_v4_prediction_results.csv",
                        mime="text/csv",
                    )

        except Exception as error:
            st.error("Prediction pipeline failed.")
            st.exception(error)

    else:
        st.info(
            "Upload a CSV with the 30 biomedical features to run a live "
            "Classical or Hybrid Quantum prediction."
        )


# ============================================================
# OWNERSHIP
# ============================================================

elif page == "PathQ Omics Lab":

    import pathq_pages

    pathq_pages.render_pathq_lab()


elif page == "Clinical Safety Audit":

    import pathq_pages

    pathq_pages.render_safety_audit()


elif page == "Ownership":

    st.markdown('<div class="section-title">Project Ownership & Development</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 2])

    with left:
        if LOGO_PATH:
            st.image(str(LOGO_PATH), use_container_width=True)
        else:
            st.markdown("# ⚛️ QUANTARA")

    with right:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">QUANTARA</div>
            <div class="hero-subtitle">
                A research platform exploring the integration of biomedical
                machine learning and hybrid quantum-enhanced intelligence.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="card">
        <div class="metric-label">PROJECT CREATOR & OWNER</div>
        <div class="metric-value">Raamprasaanth Subramanian</div>
        <div class="metric-sub">
            Biotechnology • Artificial Intelligence • Machine Learning •
            Quantum Computing
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.link_button(
        "View LinkedIn Profile",
        "https://www.linkedin.com/in/raamprasaanth-subramanian-412425292/",
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div class="footer-box">
    <h3>⚛️ QUANTARA</h3>
    Hybrid Quantum-Classical Intelligence for Biomedical Research
    <br><br>
    Developed & Owned by <b>Raamprasaanth Subramanian</b>
</div>
""", unsafe_allow_html=True)

"""Fast correctness tests.  Run:  pytest -q"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- clinical fix
def test_clinical_metrics_malignant_is_positive():
    from src.clinical_metrics_fix import clinical_metrics

    # 0 = malignant (positive), 1 = benign.  confusion [[39,3],[3,69]] (V4 test set)
    y_true = np.array([0] * 42 + [1] * 72)
    y_pred = np.array([0] * 39 + [1] * 3 + [0] * 3 + [1] * 69)
    m = clinical_metrics(y_true, y_pred)
    assert m["TP_malignant_caught"] == 39 and m["FN_malignant_missed"] == 3
    assert m["sensitivity_malignant"] == pytest.approx(39 / 42)   # NOT 69/72
    assert m["specificity"] == pytest.approx(69 / 72)


def test_v4_patched_clinical_function():
    from src.quantara_v4_trainable import calculate_clinical_metrics  # noqa: PLC0415

    out = calculate_clinical_metrics(np.array([[39, 3], [3, 69]]))
    assert out["sensitivity"] == pytest.approx(39 / 42)


# --------------------------------------------------------------------- V4 model
def test_v4_inference_reproduces_saved_predictions():
    from sklearn.model_selection import train_test_split

    from src import v4_inference

    raw = pd.read_csv(ROOT / "data" / "raw" / "breast_cancer_raw.csv")
    X, y = raw.drop(columns="target"), raw["target"]
    _, Xte, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    saved = pd.read_csv(ROOT / "results" / "v4_test_predictions.csv")
    out = v4_inference.predict(Xte)
    assert (out["label"] == saved["predicted"].values).all()
    assert np.abs(out["p_benign"] - saved["probability"].values).max() < 1e-9


# ------------------------------------------------------------------- PathQ bio
def test_curated_graph_is_valid():
    from src.pathq import pathways as P

    e = P.curated_edges()
    assert len(e) == len(set(e)) == 10
    assert all(0 <= i < j < P.N_QUBITS for i, j in e)
    assert len(P.dense_edges()) == 28
    assert len(P.random_edges(8, 10, seed=1)) == 10


def test_pathway_scorer_shapes_and_no_leakage():
    from src.pathq import data as D, pathways as P

    X, y, _ = D.load_golub()
    sc = P.PathwayScorer().fit(X.iloc[:20])
    S = sc.transform(X.iloc[20:])
    assert S.shape == (28, P.N_QUBITS)
    # scorer statistics come from the first 20 samples only
    assert np.allclose(sc.mu_, X.iloc[:20].values.mean(0))
    am = P.AngleMapper().fit(sc.transform(X.iloc[:20]))
    A = am.transform(S)
    assert (A > 0).all() and (A < np.pi).all()


def test_pathq_decomposition_is_exact_and_learns():
    from src.pathq import data as D, pathways as P
    from src.pathq.circuit import PathQClassifier

    X, y, _ = D.load_golub()
    sc = P.PathwayScorer().fit(X)
    A = P.AngleMapper().fit_transform(sc.transform(X))
    m = PathQClassifier(P.curated_edges(), epochs=25, seed=0).fit(A, y)
    assert m.loss_history_[-1] < m.loss_history_[0]
    ex = m.explain(A[:6])
    _, _, w, b = m._unpack(np.asarray(m.params_))
    recon = ex["contributions"].sum(1) + float(m.train_features_.mean(0) @ np.asarray(w) + float(b))
    assert np.abs(recon - ex["logit"]).max() < 1e-9


def test_pathq_noise_and_shots_run():
    from src.pathq import pathways as P
    from src.pathq.circuit import PathQClassifier

    rng = np.random.default_rng(0)
    A = rng.uniform(0.2, 3.0, (6, 8))
    y = np.array([0, 1] * 3)
    m = PathQClassifier(P.curated_edges(), epochs=3).fit(A, y)
    p0 = m.predict_proba(A)
    assert np.abs(m.predict_proba(A, noise_p=0.01) - p0).max() < 0.2
    assert np.abs(m.predict_proba(A, shots=4000) - p0).max() < 0.2


# --------------------------------------------------------------------- simulator
def test_simulator_controls_have_zero_purity_and_signal_grows_with_purity():
    from src.pathq import pathways as P
    from src.pathq.simulator import simulate_cohort

    X, y, meta = simulate_cohort(n_controls=60, n_cases=70, seed=3)
    assert (meta.loc[y == 0, "purity"] == 0).all()
    S = P.PathwayScorer().fit(X).transform(X)
    prolif = S[:, 0]
    lo = prolif[(meta.purity > 0) & (meta.purity <= 0.02)].mean()
    hi = prolif[meta.purity >= 0.5].mean()
    assert hi > lo


def test_generic_loader_roundtrip(tmp_path):
    from src.pathq.data import load_expression_csv

    df = pd.DataFrame({"GENE1": [1.0, 2.0, 3.0], "GENE2": [3.0, 2.0, 1.0], "label": [0, 1, 1]},
                      index=["a", "b", "c"])
    f = tmp_path / "c.csv"
    df.to_csv(f)
    X, y, ids = load_expression_csv(f)
    assert X.shape == (3, 2) and y.tolist() == [0, 1, 1] and ids == ["a", "b", "c"]

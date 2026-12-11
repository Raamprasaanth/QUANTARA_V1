"""
PathQ experiments on REAL data (Golub leukemia expression).

    python -m src.pathq.benchmark learning-curve   # data-efficiency ablation
    python -m src.pathq.benchmark explain          # pathway / interaction attribution
    python -m src.pathq.benchmark noise            # depolarising noise + finite shots

Scientific question
-------------------
Golub ALL-vs-AML is easy with the full cohort (ceiling effect), so the useful
question is DATA EFFICIENCY: with only n labelled patients, does compressing
genes into biologically meaningful pathway qubits (and entangling along real
pathway crosstalk) help, compared with
   (a) blind PCA compression, (b) all-gene classical models,
   (c) the same circuit with NO / RING / DENSE / RANDOM entanglement?

Every comparison is paired (same train/test draws for all models).
Everything (scorer, angle mapper, PCA, scalers) is fit on the training split.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import data as D
from . import pathways as P
from .circuit import PathQClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT = PROJECT_ROOT / "results" / "pathq"
OUT.mkdir(parents=True, exist_ok=True)


def balanced_train_idx(y, n_train, rng):
    per = n_train // 2
    idx = []
    for c in (0, 1):
        idx += list(rng.choice(np.where(y == c)[0], per, replace=False))
    return np.array(sorted(idx))


def metrics(y_true, proba):
    return {
        "acc": float(((proba >= 0.5) == y_true).mean()),
        "auc": float(roc_auc_score(y_true, proba)),
        "bal_acc": float(balanced_accuracy_score(y_true, (proba >= 0.5).astype(int))),
    }


# --------------------------------------------------------------------------- #
def run_learning_curve(sizes=(6, 10, 16, 24, 32), repeats=8, epochs=80, verbose=True, time_budget=None):
    X, y, _ = D.load_golub()
    csv_path = OUT / "learning_curve_raw.csv"
    rows = []
    done = set()
    if csv_path.exists():  # resume support: keep completed (n_train, repeat) draws
        prev = pd.read_csv(csv_path)
        prev = prev[(prev.repeat < repeats) & prev.n_train.isin(sizes)]
        rows = prev.to_dict("records")
        done = {(int(a), int(b)) for a, b in zip(prev.n_train, prev.repeat)
                if (prev[(prev.n_train == a) & (prev.repeat == b)].shape[0] >= 10)}
    t_all = time.time()
    for n_train in sizes:
        for rep in range(repeats):
            if (n_train, rep) in done:
                continue
            if time_budget and time.time() - t_all > time_budget:
                return pd.DataFrame(rows)
            rows = [r for r in rows if not (r["n_train"] == n_train and r["repeat"] == rep)]
            rng = np.random.default_rng(10_000 * n_train + rep)
            tr = balanced_train_idx(y, n_train, rng)
            te = np.setdiff1d(np.arange(len(y)), tr)
            Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]

            scorer = P.PathwayScorer().fit(Xtr)
            Str, Ste = scorer.transform(Xtr), scorer.transform(Xte)
            amap = P.AngleMapper().fit(Str)
            Atr, Ate = amap.transform(Str), amap.transform(Ste)

            def log(model, proba, secs):
                rows.append(
                    dict(n_train=n_train, repeat=rep, model=model, n_test=len(te),
                         seconds=round(secs, 2), **metrics(yte, proba))
                )

            # ---------------- classical baselines ----------------
            t = time.time()
            m = LogisticRegression(C=1.0, max_iter=2000).fit(Str, ytr)
            log("LR | 8 pathway scores", m.predict_proba(Ste)[:, 1], time.time() - t)

            t = time.time()
            # NOTE: SVC(probability=True) runs an internal 5-fold CV for Platt
            # scaling, which is ill-defined with 3 samples/class.  Use the raw
            # decision function through a sigmoid instead (fair at tiny n).
            m = make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=0)).fit(Str, ytr)
            log("SVM-RBF | 8 pathway scores", 1 / (1 + np.exp(-m.decision_function(Ste))), time.time() - t)

            t = time.time()
            k = min(8, n_train - 1)
            m = make_pipeline(StandardScaler(), PCA(k, random_state=0),
                              LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, ytr)
            log("LR | blind PCA-8 of genes", m.predict_proba(Xte)[:, 1], time.time() - t)

            t = time.time()
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(Xtr, ytr)
            log("LR | all 9,020 genes", m.predict_proba(Xte)[:, 1], time.time() - t)

            t = time.time()
            m = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(Xtr, ytr)
            log("RandomForest | all genes", m.predict_proba(Xte)[:, 1], time.time() - t)

            # ---------------- PathQ variants (same input angles) ----------------
            n_bio = len(P.curated_edges())
            variants = {
                "PathQ | bio-graph (10 ZZ)": P.curated_edges(),
                "PathQ | no entanglement": P.no_edges(),
                "PathQ | ring": P.ring_edges(),
                "PathQ | dense (28 ZZ)": P.dense_edges(),
                "PathQ | random graph (10 ZZ)": P.random_edges(P.N_QUBITS, n_bio, seed=n_train * 100 + rep),
            }
            for name, edges in variants.items():
                t = time.time()
                q = PathQClassifier(edges, epochs=epochs, seed=rep).fit(Atr, ytr)
                log(name, q.predict_proba(Ate), time.time() - t)

            pd.DataFrame(rows).to_csv(csv_path, index=False)
            if verbose:
                print(f"[{time.time()-t_all:6.0f}s] n_train={n_train} repeat={rep+1}/{repeats} done", flush=True)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def run_explain(epochs=120):
    """Train on ALL 48 samples (explanation only, not for performance claims)
    and decompose predictions into pathway / interaction contributions."""
    X, y, ids = D.load_golub()
    scorer = P.PathwayScorer().fit(X)
    S = scorer.transform(X)
    amap = P.AngleMapper().fit(S)
    A = amap.transform(S)
    q = PathQClassifier(P.curated_edges(), epochs=epochs, seed=0).fit(A, y)
    ex = q.explain(A)
    names = q.feature_names(P.QUBIT_NAMES)

    contrib = pd.DataFrame(ex["contributions"], columns=names, index=ids)
    contrib["label"] = np.where(y == 1, "AML", "ALL")
    contrib.to_csv(OUT / "explain_contributions_per_sample.csv")
    mean_by_class = contrib.groupby("label").mean(numeric_only=True).T
    mean_by_class["AML_minus_ALL"] = mean_by_class["AML"] - mean_by_class["ALL"]
    mean_by_class.to_csv(OUT / "explain_mean_contribution_by_class.csv")

    occl = pd.DataFrame(ex["occlusion"], columns=P.QUBIT_NAMES, index=ids)
    occl.to_csv(OUT / "explain_occlusion_per_sample.csv")

    # exactness check of additive decomposition
    _, _, w, b = q._unpack(np.asarray(q.params_))
    recon = ex["contributions"].sum(1) + float(
        np.asarray(q.train_features_.mean(0) @ np.asarray(w)) + float(b)
    )
    max_err = float(np.abs(recon - ex["logit"]).max())

    # biological sanity: univariate pathway differences ALL vs AML (train stats)
    from scipy import stats

    sanity = []
    for i, nm in enumerate(P.QUBIT_NAMES):
        t, p = stats.ttest_ind(S[y == 1, i], S[y == 0, i], equal_var=False)
        sanity.append(dict(pathway=nm, mean_z_ALL=S[y == 0, i].mean(), mean_z_AML=S[y == 1, i].mean(),
                           welch_t=t, p_value=p))
    pd.DataFrame(sanity).to_csv(OUT / "explain_pathway_univariate_sanity.csv", index=False)
    np.save(OUT / "pathq_bio_model_params.npy", np.asarray(q.params_))
    json.dump(
        {
            "train_accuracy": float((q.predict(A) == y).mean()),
            "decomposition_max_abs_error": max_err,
            "coverage_genes_measured_vs_set": scorer.coverage_,
            "edges": [(P.QUBIT_NAMES[i], P.QUBIT_NAMES[j]) for i, j in q.edges],
            "note": "Model trained on all 48 samples for EXPLANATION only; not a performance estimate.",
        },
        open(OUT / "explain_summary.json", "w"),
        indent=2,
    )
    return mean_by_class, max_err


# --------------------------------------------------------------------------- #
def run_noise(n_train=24, repeats=3, epochs=80, noise_levels=(0.0, 0.002, 0.01, 0.03),
              shot_levels=(50, 200, 1000, 5000), rep_offset=0):
    """Hardware-realism: depolarising noise (density-matrix simulator) and
    finite-shot sampling.  Bio-graph (sparse) vs dense (all-to-all) circuit."""
    X, y, _ = D.load_golub()
    rows = []
    f_raw = OUT / "noise_raw.csv"
    if rep_offset and f_raw.exists():  # append to earlier repeats (resume)
        rows = pd.read_csv(f_raw).to_dict("records")
    for rep in range(rep_offset, rep_offset + repeats):
        rng = np.random.default_rng(555 + rep)
        tr = balanced_train_idx(y, n_train, rng)
        te = np.setdiff1d(np.arange(len(y)), tr)
        scorer = P.PathwayScorer().fit(X.iloc[tr])
        amap = P.AngleMapper().fit(scorer.transform(X.iloc[tr]))
        Atr = amap.transform(scorer.transform(X.iloc[tr]))
        Ate = amap.transform(scorer.transform(X.iloc[te]))
        for name, edges in [("bio-graph (10 ZZ)", P.curated_edges()), ("dense (28 ZZ)", P.dense_edges())]:
            q = PathQClassifier(edges, epochs=epochs, seed=rep).fit(Atr, y[tr])
            p_exact = q.predict_proba(Ate)
            rows.append(dict(kind="ideal", level=0.0, model=name, repeat=rep,
                             **metrics(y[te], p_exact), mean_abs_dp=0.0))
            for pn in noise_levels[1:]:
                p = q.predict_proba(Ate, noise_p=pn)
                rows.append(dict(kind="depolarising", level=pn, model=name, repeat=rep,
                                 **metrics(y[te], p), mean_abs_dp=float(np.abs(p - p_exact).mean())))
            for sh in shot_levels:
                p = q.predict_proba(Ate, shots=sh)
                rows.append(dict(kind="shots", level=float(sh), model=name, repeat=rep,
                                 **metrics(y[te], p), mean_abs_dp=float(np.abs(p - p_exact).mean())))
        pd.DataFrame(rows).to_csv(OUT / "noise_raw.csv", index=False)
        print(f"noise repeat {rep+1} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["learning-curve", "explain", "noise", "all"])
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--budget", type=int, default=None, help="seconds; stop cleanly and resume later")
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    if a.task in ("learning-curve", "all"):
        run_learning_curve(repeats=a.repeats, epochs=a.epochs, time_budget=a.budget)
    if a.task in ("explain", "all"):
        run_explain()
    if a.task in ("noise", "all"):
        run_noise(epochs=a.epochs)

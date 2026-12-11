"""
Bring-your-own-cohort evaluation engine (used by the Streamlit app and CLI).

    from src.pathq.platform import evaluate_cohort
    summary, per_fold, coverage = evaluate_cohort(X, y)

X: DataFrame (samples x gene SYMBOLS, log-scale), y: 0/1 labels (1 = disease).
Runs stratified k-fold CV comparing PathQ (bio-graph and no-entanglement) with
classical baselines on the SAME folds; everything is fit inside each fold.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import pathways as P
from .circuit import PathQClassifier

warnings.filterwarnings("ignore")


def pathway_coverage(X: pd.DataFrame) -> pd.DataFrame:
    """How many genes of each Hallmark set are measured in this cohort."""
    sc = P.PathwayScorer().fit(X)
    return pd.DataFrame(
        [
            dict(qubit=s, hallmark=h, capability=c, genes_measured=sc.coverage_[s][0],
                 genes_in_set=sc.coverage_[s][1])
            for s, h, c in P.PANEL
        ]
    )


def evaluate_cohort(X: pd.DataFrame, y, n_splits: int = 5, epochs: int = 60, seed: int = 0,
                    progress=None):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) != 2:
        raise ValueError("Labels must contain both classes (0/1).")
    min_class = np.bincount(y).min()
    if min_class < n_splits:
        n_splits = int(max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    coverage = pathway_coverage(X)
    rows = []
    for k, (tr, te) in enumerate(skf.split(X, y)):
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        scorer = P.PathwayScorer().fit(Xtr)
        Str, Ste = scorer.transform(Xtr), scorer.transform(Xte)
        amap = P.AngleMapper().fit(Str)
        Atr, Ate = amap.transform(Str), amap.transform(Ste)
        preds = {}
        preds["LR | 8 pathway scores"] = LogisticRegression(max_iter=2000).fit(Str, ytr).predict_proba(Ste)[:, 1]
        kpca = int(min(8, len(tr) - 1))
        preds["LR | blind PCA-8 of genes"] = make_pipeline(
            StandardScaler(), PCA(kpca, random_state=0), LogisticRegression(max_iter=2000)
        ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        preds["LR | all genes"] = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)
        ).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        bs = 64 if len(tr) > 64 else None
        for name, edges in [("PathQ | bio-graph", P.curated_edges()), ("PathQ | no entanglement", P.no_edges())]:
            q = PathQClassifier(edges, epochs=epochs, batch_size=bs, seed=seed + k).fit(Atr, ytr)
            preds[name] = q.predict_proba(Ate)
        for name, p in preds.items():
            rows.append(dict(fold=k, model=name, acc=float(((p >= 0.5) == yte).mean()),
                             auc=float(roc_auc_score(yte, p)) if len(np.unique(yte)) == 2 else np.nan))
        if progress:
            progress((k + 1) / n_splits)
    per_fold = pd.DataFrame(rows)
    summary = per_fold.groupby("model").agg(acc=("acc", "mean"), acc_sd=("acc", "std"),
                                            auc=("auc", "mean"), auc_sd=("auc", "std")).reset_index()
    return summary.sort_values("auc", ascending=False), per_fold, coverage

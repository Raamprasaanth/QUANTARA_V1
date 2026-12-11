"""
Early-detection stress test on the SYNTHETIC PathQ-Sim cohort.

    python -m src.pathq.early_detection

Reports, per tumour-fraction bin and per stage, the SENSITIVITY AT 95%
SPECIFICITY (the way screening tests such as multi-cancer early-detection
assays are judged) for PathQ and classical baselines.

REMINDER: the cohort is simulated - results describe pipeline behaviour under
a controlled signal-dilution model, NOT clinical performance.
"""
from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import pathways as P
from .benchmark import OUT
from .circuit import PathQClassifier
from .simulator import simulate_cohort

warnings.filterwarnings("ignore")


def sens_at_spec(y, score, mask, specificity=0.95):
    """Sensitivity of the cases selected by `mask`, at the score threshold that
    gives `specificity` on the controls of the same test set."""
    thr = np.quantile(score[y == 0], specificity)
    sel = (y == 1) & mask
    return float((score[sel] > thr).mean()) if sel.any() else float("nan")


def run(seeds=(0, 1, 2, 3), epochs=100, batch_size=64, verbose=True):
    rows_bin, rows_stage, rows_auc = [], [], []
    t0 = time.time()
    for seed in seeds:
        X, y, meta = simulate_cohort(seed=seed)
        strat = np.where(y == 0, -1.0, meta["purity"].values)
        tr, te = train_test_split(np.arange(len(y)), test_size=0.4, random_state=seed, stratify=strat)
        Xtr, Xte, ytr, yte = X.iloc[tr], X.iloc[te], y[tr], y[te]
        mte = meta.iloc[te]

        scorer = P.PathwayScorer().fit(Xtr)
        Str, Ste = scorer.transform(Xtr), scorer.transform(Xte)
        amap = P.AngleMapper().fit(Str)
        Atr, Ate = amap.transform(Str), amap.transform(Ste)

        scores = {}
        scores["LR | 8 pathway scores"] = LogisticRegression(C=1.0, max_iter=2000).fit(Str, ytr).predict_proba(Ste)[:, 1]
        m = make_pipeline(StandardScaler(), PCA(8, random_state=0), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, ytr)
        scores["LR | blind PCA-8 of genes"] = m.predict_proba(Xte)[:, 1]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(Xtr, ytr)
        scores["LR | all genes"] = m.predict_proba(Xte)[:, 1]
        for name, edges in [("PathQ | bio-graph", P.curated_edges()), ("PathQ | no entanglement", P.no_edges())]:
            q = PathQClassifier(edges, epochs=epochs, batch_size=batch_size, seed=seed).fit(Atr, ytr)
            scores[name] = q.predict_proba(Ate)

        for name, s in scores.items():
            rows_auc.append(dict(seed=seed, model=name, auc=roc_auc_score(yte, s)))
            for pb in sorted(set(mte["purity"]) - {0.0}):
                rows_bin.append(dict(seed=seed, model=name, purity=pb,
                                     sens_at_95spec=sens_at_spec(yte, s, (mte["purity"] == pb).values)))
            for st in ("I", "II", "III", "IV"):
                rows_stage.append(dict(seed=seed, model=name, stage=st,
                                       sens_at_95spec=sens_at_spec(yte, s, (mte["stage"] == st).values)))
        if verbose:
            print(f"[{time.time()-t0:5.0f}s] seed {seed} done", flush=True)

    pd.DataFrame(rows_auc).to_csv(OUT / "sim_auc_raw.csv", index=False)
    pd.DataFrame(rows_bin).to_csv(OUT / "sim_sensitivity_by_purity_raw.csv", index=False)
    pd.DataFrame(rows_stage).to_csv(OUT / "sim_sensitivity_by_stage_raw.csv", index=False)
    return pd.DataFrame(rows_auc), pd.DataFrame(rows_bin), pd.DataFrame(rows_stage)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    auc, b, s = run(seeds=tuple(range(a.seeds)), epochs=a.epochs)
    print(auc.groupby("model").auc.mean().round(3))
    print(b.groupby(["model", "purity"]).sens_at_95spec.mean().unstack().round(2))

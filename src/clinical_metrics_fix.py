"""
Corrected clinical metrics for QUANTARA (malignant = positive class).

WHY THIS FILE EXISTS
--------------------
The WDBC convention used throughout QUANTARA is 0 = malignant, 1 = benign.
scikit-learn's recall_score / the original ``calculate_clinical_metrics``
implicitly treat label 1 (benign) as the "positive" class, so the reported
"sensitivity" was really the *benign* recall.  For early-disease detection the
clinically meaningful sensitivity is the fraction of **malignant** cases that
are caught.  This script recomputes every clinical metric from the saved test
predictions with malignant as the positive class and adds Wilson 95% CIs.

Usage:  python -m src.clinical_metrics_fix
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

MALIGNANT = 0  # WDBC convention used by QUANTARA


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (float(max(0.0, centre - half)), float(min(1.0, centre + half)))


def clinical_metrics(y_true, y_pred, positive: int = MALIGNANT) -> dict:
    """Clinical metrics with an explicit positive (disease) class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    pos_t, pos_p = y_true == positive, y_pred == positive
    tp = int(np.sum(pos_t & pos_p))
    fn = int(np.sum(pos_t & ~pos_p))
    fp = int(np.sum(~pos_t & pos_p))
    tn = int(np.sum(~pos_t & ~pos_p))

    def ratio(a, b):
        return a / b if b else float("nan")

    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    ppv, npv = ratio(tp, tp + fp), ratio(tn, tn + fn)
    s_lo, s_hi = wilson_interval(tp, tp + fn)
    p_lo, p_hi = wilson_interval(tn, tn + fp)
    mcc_den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else float("nan")
    return {
        "TP_malignant_caught": tp,
        "FN_malignant_missed": fn,
        "FP_benign_flagged": fp,
        "TN_benign_cleared": tn,
        "sensitivity_malignant": sens,
        "sensitivity_ci_low": s_lo,
        "sensitivity_ci_high": s_hi,
        "specificity": spec,
        "specificity_ci_low": p_lo,
        "specificity_ci_high": p_hi,
        "ppv": ppv,
        "npv": npv,
        "accuracy": (tp + tn) / len(y_true),
        "balanced_accuracy": np.nanmean([sens, spec]),
        "mcc": mcc,
    }


def main() -> pd.DataFrame:
    preds = pd.read_csv(RESULTS_DIR / "standardized_test_predictions.csv")
    rows = []
    for model, grp in preds.groupby("Model", sort=False):
        m = clinical_metrics(grp["True Label"], grp["Prediction"])
        m = {"model": model, **m}
        rows.append(m)
    out = pd.DataFrame(rows).sort_values(
        "sensitivity_malignant", ascending=False
    )
    out.to_csv(RESULTS_DIR / "clinical_metrics_malignant_positive.csv", index=False)
    (RESULTS_DIR / "clinical_metrics_malignant_positive.json").write_text(
        json.dumps(out.to_dict(orient="records"), indent=2)
    )
    return out


if __name__ == "__main__":
    df = main()
    pd.set_option("display.width", 200)
    print(
        df[
            [
                "model",
                "FN_malignant_missed",
                "sensitivity_malignant",
                "specificity",
                "ppv",
                "npv",
            ]
        ].round(4).to_string(index=False)
    )

"""
Data loaders for PathQ.

1. ``load_golub()``  - REAL public cancer expression data (Golub et al., 1999;
   Affymetrix HG-U95Av2; 24 ALL + 24 AML bone-marrow samples; 9,020 gene
   symbols after collapsing probes).  Shipped in data/omics/.
2. ``load_expression_csv()`` - bring your OWN public cohort (TCGA via
   GDC / UCSC Xena, GEO series matrix, cfDNA methylation gene scores ...).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OMICS_DIR = PROJECT_ROOT / "data" / "omics"


def log2_floor(X: pd.DataFrame, floor: float = 20.0) -> pd.DataFrame:
    """Standard Affymetrix preprocessing: floor at 20, then log2."""
    return np.log2(X.clip(lower=floor))


def load_golub() -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Returns (X samples x genes [log2], y [0=ALL, 1=AML], sample_ids)."""
    raw = pd.read_csv(OMICS_DIR / "golub_leukemia_expression_raw.csv.gz", index_col=0)
    X = log2_floor(raw)
    y = np.array([1 if s.startswith("AML") else 0 for s in X.index])
    return X, y, list(X.index)


def load_expression_csv(
    path: str | Path,
    label_column: str = "label",
    positive_label=1,
    log_transform: bool = False,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Generic loader.

    CSV layout: one row per sample, one column per GENE SYMBOL, plus a
    ``label_column`` (1/positive_label = disease, 0 = control).  If the values
    are raw counts/intensities set ``log_transform=True`` (log2(x+1)).
    """
    df = pd.read_csv(path, index_col=0)
    if label_column not in df.columns:
        raise ValueError(f"'{label_column}' column not found in {path}")
    y = (df.pop(label_column).values == positive_label).astype(int)
    X = df.apply(pd.to_numeric, errors="coerce")
    if X.isnull().values.any():
        X = X.fillna(X.median())
    if log_transform:
        X = np.log2(X.clip(lower=0) + 1)
    X.columns = X.columns.astype(str)
    return X, y, list(X.index)

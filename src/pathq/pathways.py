"""
PathQ biology layer
===================

Maps high-dimensional expression data onto a *small, biologically meaningful
qubit register*: one qubit per cancer-hallmark pathway (MSigDB Hallmark sets).

Design choices (all made a-priori from cancer biology, NOT tuned on labels, so
there is no label leakage in pathway selection):

* The 8-pathway panel covers 8 of the Hanahan & Weinberg cancer capabilities.
* The qubit coupling graph encodes well-established pathway crosstalk.
  A purely data-driven alternative (gene-set overlap) is also provided.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
HALLMARK_GMT = PROJECT_ROOT / "data" / "omics" / "hallmark_h.all.v7.0.symbols.gmt"

# (short qubit name, MSigDB Hallmark set, cancer capability it represents)
PANEL = [
    ("PROLIF", "HALLMARK_G2M_CHECKPOINT", "Sustained proliferation"),
    ("P53", "HALLMARK_P53_PATHWAY", "Evading growth suppressors"),
    ("APOPT", "HALLMARK_APOPTOSIS", "Resisting cell death"),
    ("DNAREP", "HALLMARK_DNA_REPAIR", "Genome instability"),
    ("EMT", "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION", "Invasion & metastasis"),
    ("ANGIO", "HALLMARK_ANGIOGENESIS", "Induced angiogenesis"),
    ("IMMUNE", "HALLMARK_INFLAMMATORY_RESPONSE", "Tumour-promoting inflammation"),
    ("GLYCO", "HALLMARK_GLYCOLYSIS", "Reprogrammed energy metabolism"),
]
QUBIT_NAMES = [p[0] for p in PANEL]
N_QUBITS = len(PANEL)
_IDX = {name: i for i, name in enumerate(QUBIT_NAMES)}

# Curated pathway-crosstalk graph (textbook cancer biology; editable).
#   P53-APOPT   : p53 transactivates pro-apoptotic genes (BAX, PUMA, NOXA)
#   P53-PROLIF  : p53/p21 enforces G1/S & G2/M arrest
#   P53-DNAREP  : p53 coordinates the DNA-damage response
#   DNAREP-PROLIF: DNA-damage checkpoints gate mitosis
#   P53-GLYCO   : p53 restrains glycolysis (TIGAR, SCO2)
#   GLYCO-ANGIO : HIF1 couples glycolysis to VEGF-driven angiogenesis
#   EMT-ANGIO   : EMT programmes and angiogenic signalling co-activate
#   IMMUNE-EMT  : NF-kB / TGF-b inflammation drives EMT
#   IMMUNE-ANGIO: inflammatory cytokines promote angiogenesis
#   APOPT-IMMUNE: TNF signalling sits at apoptosis/inflammation interface
CURATED_EDGES_NAMED = [
    ("P53", "APOPT"),
    ("P53", "PROLIF"),
    ("P53", "DNAREP"),
    ("DNAREP", "PROLIF"),
    ("P53", "GLYCO"),
    ("GLYCO", "ANGIO"),
    ("EMT", "ANGIO"),
    ("IMMUNE", "EMT"),
    ("IMMUNE", "ANGIO"),
    ("APOPT", "IMMUNE"),
]


def curated_edges() -> list[tuple[int, int]]:
    return sorted(tuple(sorted((_IDX[a], _IDX[b]))) for a, b in CURATED_EDGES_NAMED)


def no_edges() -> list[tuple[int, int]]:
    return []


def ring_edges(n: int = N_QUBITS) -> list[tuple[int, int]]:
    return sorted(tuple(sorted((i, (i + 1) % n))) for i in range(n))


def dense_edges(n: int = N_QUBITS) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def random_edges(n: int, m: int, seed: int) -> list[tuple[int, int]]:
    """Random graph with the same edge count m as the curated graph."""
    rng = np.random.default_rng(seed)
    all_pairs = dense_edges(n)
    pick = rng.choice(len(all_pairs), size=m, replace=False)
    return sorted(all_pairs[i] for i in pick)


def read_gmt(path: Path = HALLMARK_GMT) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) > 2:
                sets[parts[0]] = parts[2:]
    return sets


def overlap_edges(k_per_node: int = 2, gmt: dict | None = None) -> list[tuple[int, int]]:
    """Data-driven graph: connect each pathway to its k most gene-overlapping
    partners (Jaccard on the Hallmark gene sets)."""
    gmt = gmt or read_gmt()
    sets = [set(gmt[p[1]]) for p in PANEL]
    edges = set()
    for i in range(N_QUBITS):
        jac = [
            (len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])), j)
            for j in range(N_QUBITS)
            if j != i
        ]
        for _, j in sorted(jac, reverse=True)[:k_per_node]:
            edges.add(tuple(sorted((i, j))))
    return sorted(edges)


class PathwayScorer:
    """Gene-level expression -> 8 pathway activity scores.

    score_p(sample) = mean over genes g in pathway p of z_g(sample), where the
    per-gene mean / std are estimated on the TRAINING data only.
    Input is a DataFrame (samples x genes, log-scale, symbol columns).
    """

    def __init__(self, panel=PANEL, gmt: dict | None = None):
        self.panel = panel
        self.gmt = gmt or read_gmt()

    def fit(self, X: pd.DataFrame, y=None):
        genes = pd.Index(X.columns.astype(str))
        self.mu_ = X.values.mean(axis=0)
        sd = X.values.std(axis=0)
        self.sd_ = np.where(sd < 1e-8, 1.0, sd)
        self.gene_index_ = {g: i for i, g in enumerate(genes)}
        self.members_ = []
        self.coverage_ = {}
        for short, hallmark, _ in self.panel:
            idx = [self.gene_index_[g] for g in self.gmt[hallmark] if g in self.gene_index_]
            if len(idx) < 5:
                raise ValueError(f"Pathway {hallmark} has <5 measured genes")
            self.members_.append(np.array(idx))
            self.coverage_[short] = (len(idx), len(self.gmt[hallmark]))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        Z = (X.values - self.mu_) / self.sd_
        return np.column_stack([Z[:, idx].mean(axis=1) for idx in self.members_])

    def fit_transform(self, X, y=None):
        return self.fit(X).transform(X)


class AngleMapper:
    """Pathway scores -> rotation angles in (0, pi) via a train-fit sigmoid.
    Smooth and outlier-safe (unlike min-max, which test data can overflow)."""

    def fit(self, S: np.ndarray):
        self.mu_ = S.mean(axis=0)
        sd = S.std(axis=0)
        self.sd_ = np.where(sd < 1e-8, 1.0, sd)
        return self

    def transform(self, S: np.ndarray) -> np.ndarray:
        z = (S - self.mu_) / self.sd_
        return np.pi / (1.0 + np.exp(-z))

    def fit_transform(self, S):
        return self.fit(S).transform(S)

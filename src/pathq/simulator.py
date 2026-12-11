"""
PathQ-Sim: SYNTHETIC early-detection stress-test cohort
=======================================================

!!  THIS DATA IS SIMULATED.  It is NOT patient data and must never be quoted as
!!  clinical evidence.  Its only purpose is to stress-test the PathQ pipeline
!!  along two axes that real early-detection cohorts are organised around and
!!  that no small public file lets us test directly:
!!      * tumour fraction (purity / ctDNA-like dilution of the disease signal)
!!      * stage (signal strength grows with stage)

Generative model (gene level, log2 scale)
-----------------------------------------
normal_s,g   = mu_g + sum_p lambda_gp * a_sp             a_sp ~ N(0, bio_sd)
                                                         (shared pathway-level
                                                          biological variability
                                                          -> realistic co-expression)
tumour_s,g   = normal_s,g + stage_mult * sum_p delta_p * r_g * [g in pathway p]
observed_s,g = log2( (1-f_s) 2^normal + f_s 2^tumour ) + batch_b,g + N(0, tech_sd)

f_s = tumour fraction (0 for controls), stage_mult in {0.5, 0.7, 0.9, 1.0}.
The 8 tumour pathway effects (delta_p) and directions follow textbook cancer
biology (proliferation/DNA-repair/EMT/angiogenesis/immune/glycolysis up,
p53-target & apoptosis programmes down) but the magnitudes are ARBITRARY.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pathways as P

# arbitrary but biologically-signed log2 effects at full purity & stage IV
DELTA = {
    "PROLIF": +1.2, "P53": -0.6, "APOPT": -0.5, "DNAREP": +0.7,
    "EMT": +0.8, "ANGIO": +0.6, "IMMUNE": +0.5, "GLYCO": +0.9,
}
STAGE_MULT = {"I": 0.5, "II": 0.7, "III": 0.9, "IV": 1.0}
DEFAULT_PURITY_BINS = (0.01, 0.02, 0.05, 0.10, 0.25, 0.50, 1.00)


def simulate_cohort(
    n_controls: int = 150,
    n_cases: int = 147,
    n_background_genes: int = 1500,
    purity_bins=DEFAULT_PURITY_BINS,
    stage_probs=(0.35, 0.30, 0.20, 0.15),
    bio_sd: float = 0.20,
    tech_sd: float = 0.25,
    batch_sd: float = 0.15,
    n_batches: int = 3,
    seed: int = 0,
):
    """Returns (X samples x genes [log2], y [1=case], meta DataFrame)."""
    rng = np.random.default_rng(seed)
    gmt = P.read_gmt()
    panel_genes = sorted({g for _, h, _ in P.PANEL for g in gmt[h]})
    genes = panel_genes + [f"BG_{i}" for i in range(n_background_genes)]
    gidx = {g: i for i, g in enumerate(genes)}
    G = len(genes)

    mu = rng.normal(8.0, 1.5, G)
    resp = rng.uniform(0.3, 1.2, G)  # gene responsiveness to tumour programme
    loading = rng.uniform(0.5, 1.5, G)

    member = {}
    for short, hallmark, _ in P.PANEL:
        member[short] = np.array([gidx[g] for g in gmt[hallmark] if g in gidx])

    tumour_shift = np.zeros(G)
    for short, idx in member.items():
        tumour_shift[idx] += DELTA[short] * resp[idx]

    N = n_controls + n_cases
    y = np.r_[np.zeros(n_controls), np.ones(n_cases)].astype(int)
    purity = np.zeros(N)
    stage = np.array(["control"] * N, dtype=object)
    bins = np.array(purity_bins)
    case_bins = np.resize(bins, n_cases)  # balanced across bins
    rng.shuffle(case_bins)
    purity[n_controls:] = case_bins
    stages = rng.choice(list(STAGE_MULT), size=n_cases, p=stage_probs)
    stage[n_controls:] = stages
    stage_mult = np.array([STAGE_MULT.get(s, 0.0) for s in stage])

    # shared pathway-level biological variability -> co-expressed modules
    normal = np.tile(mu, (N, 1))
    for short, idx in member.items():
        a = rng.normal(0, bio_sd, size=(N, 1))
        normal[:, idx] += a * loading[idx]

    tumour = normal + stage_mult[:, None] * tumour_shift[None, :]
    f = purity[:, None]
    mixed = np.log2((1 - f) * 2 ** normal + f * 2 ** tumour)

    batch = rng.integers(0, n_batches, size=N)
    batch_effect = rng.normal(0, batch_sd, size=(n_batches, G))
    X = mixed + batch_effect[batch] + rng.normal(0, tech_sd, size=(N, G))

    order = rng.permutation(N)
    meta = pd.DataFrame(
        {"label": y, "purity": purity, "stage": stage, "batch": batch}
    ).iloc[order].reset_index(drop=True)
    Xdf = pd.DataFrame(X[order], columns=genes)
    Xdf.index = [f"SIM_{i:04d}" for i in range(N)]
    meta.index = Xdf.index
    return Xdf, y[order], meta

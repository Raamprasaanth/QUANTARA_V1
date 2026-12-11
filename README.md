# QUANTARA v5 — Hybrid Quantum-Classical Early-Disease-Detection Platform

Smart India Hackathon 2026 · Problem Statement **26139** · *Hybrid Quantum Machine Learning Platform for Early Disease Detection*

> **Research software, not a medical device.** Nothing here is validated for clinical use.

QUANTARA v5 = your original **Phase 1** breast-cancer pipeline (V1–V4) **+** a clinical-metrics audit **+** **PathQ**, a
pathway-entangled quantum model for high-dimensional omics **+** a Streamlit platform tying it together.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py app            # launch the platform
pytest -q                      # 9 tests, ~20 s
python train.py audit          # corrected clinical metrics, ~1 s
python train.py pathq-quick    # smoke-test all PathQ experiments, ~2 min
python train.py pathq          # full experiments (long: ~40 min on 1 CPU)
```

## What is in the box
| Area | What | Where |
|---|---|---|
| Phase 1 | Breast-cancer WDBC: classical baselines, V1–V4 hybrid models, CV, McNemar, SHAP | `src/`, `models/`, `results/` |
| **Audit** | Sensitivity re-computed with **malignant = positive** (original code used benign) | `src/clinical_metrics_fix.py`, app page *Clinical Safety Audit* |
| V4 inference | Raw 30 features → V4 diagnosis (reproduces saved predictions to 3e-16) | `src/v4_inference.py` |
| **PathQ** | 8 hallmark-pathway qubits, biology-graph entanglement, exact explanations | `src/pathq/` |
| Experiments | Data-efficiency ablation, explainability, noise/shots, synthetic early-detection | `results/pathq/` |
| Platform | Streamlit app incl. *bring-your-own-cohort* evaluation | `app/` |

## PathQ in one paragraph
Genes → **8 MSigDB Hallmark pathway scores** (proliferation, p53, apoptosis, DNA repair, EMT, angiogenesis,
inflammation, glycolysis — 8 of the Hanahan–Weinberg cancer capabilities) → **one qubit per pathway**
(RY angle encoding) → ZZ entanglers **only along curated pathway-crosstalk edges** (10 edges vs 28 for all-to-all)
→ read out ⟨Z_i⟩ and ⟨Z_iZ_j⟩ → linear head. Because the head is linear, every prediction splits **exactly** into
per-pathway and per-pathway-interaction contributions (verified to 9e-16).

## Results (read these before you present)
### 1. Clinical audit (Phase 1, WDBC test set, 42 malignant / 72 benign)
| Model | Malignant missed | **True malignant sensitivity** | Specificity |
|---|---|---|---|
| Classical LR / SVM | 1 | 97.6% | 98.6% |
| Classical RF / Hybrid V3-Logistic / **V4** | 3 | 92.9% | 95.8–98.6% |
| Hybrid V3-SVM | 4 | 90.5% | 94.4% |

V4's originally reported "sensitivity" (95.8%) was the *benign* recall. One missed case ≈ 2.4 points, and the Wilson
intervals overlap for all models, so model differences are **not established** on this split.

### 2. PathQ on real data (Golub leukaemia, 24 ALL / 24 AML, 9,020 genes; 8 paired draws per size)
Mean held-out ROC-AUC:

| Training patients | 6 | 10 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| PathQ bio-graph (10 ZZ) | 0.80 | 0.90 | 0.90 | 0.91 | 0.90 |
| PathQ no entanglement | 0.87 | 0.92 | 0.93 | 0.94 | 0.93 |
| PathQ dense (28 ZZ) | 0.79 | 0.89 | 0.91 | 0.92 | 0.91 |
| LR on 8 pathway scores | 0.90 | 0.93 | 0.94 | 0.94 | 0.94 |
| LR on blind PCA-8 of genes | 0.97 | 0.97 | 0.98 | 0.98 | 1.00 |
| LR on all 9,020 genes | 0.97 | 0.96 | 0.97 | 0.97 | 0.98 |
| Random forest, all genes | 0.99 | 0.99 | 1.00 | 1.00 | 1.00 |

**Findings (hypothesis not supported):**
1. Biology-informed entanglement did **not** improve data efficiency. Bio-graph, random, ring, dense and
   no-entanglement circuits are not distinguishable after correction; the bio-graph is nominally *worse* than
   no-entanglement at every size (raw p = 0.008–0.04 at n ≤ 24, but smallest Holm-adjusted p = 0.07).
2. Classical models beat PathQ in every one of the 5 sizes (bio-graph loses to blind PCA-8 in 7–8 of 8 paired draws
   at each n ≤ 24). Raw p = 0.008–0.03, but Holm-adjusted p ≥ 0.07: with only 8 draws the tests are low-powered,
   yet the direction is consistent.
3. Hand-picking 8 pathways **loses information** versus data-driven compression (0.94 vs 0.98 AUC for the same classifier).
4. Not under-training: 300 epochs vs 80 leaves bio-graph AUC unchanged (0.892). The bio-graph fits training data better
   (loss 0.19 vs 0.31) but generalises worse.
5. Univariate sanity: PROLIF, DNAREP, EMT, ANGIO, IMMUNE differ between ALL and AML (p ≤ 0.005); P53, APOPT, GLYCO do not.

### 3. Hardware realism (simulated)
Trained bio-graph model: accuracy/AUC unchanged from 0 → 3 % depolarising noise per qubit per layer; predictions
within mean |Δp| ≈ 0.05 of exact at 50 shots and ≈ 0.01 at 1,000 shots (3 repeats, wide CIs). **No physical-hardware run was performed.**

### 4. Synthetic early-detection stress test (SIMULATED — not evidence)
On PathQ-Sim cohorts, all models show a detection floor: sensitivity at 95 % specificity is ≲ 0.25 for tumour fraction
≤ 10 %, ≈ 0.5 at 25 %, and ≈ 0.8–0.97 at ≥ 50 %; no model stands out (AUC 0.72–0.77). See `results/pathq/`.

## What this project can honestly claim
* A reproducible, leakage-free hybrid QML **evaluation framework** with paired statistics and honest negative results.
* A caught-and-fixed **clinical-metric labelling error**.
* **Exact pathway-level explainability** of a quantum model, and a sparse, shallow, hardware-friendly circuit.
* A **bring-your-own-cohort** platform: upload a TCGA/GEO expression CSV and get a cross-validated comparison.

It cannot claim quantum advantage, and it has not been validated on an early-stage clinical cohort.

## Using real early-detection data (next step — do this on your machine)
Real TCGA/GEO hosts were unreachable from the build environment, so no tumour-vs-normal cohort is shipped.
Download one (e.g. TCGA tumour vs adjacent-normal via GDC / UCSC Xena, or a GEO series), convert to
`samples × gene-symbol` with a `label` column, and upload it in **PathQ Omics Lab → 6 · Your own cohort**,
or call `src.pathq.platform.evaluate_cohort`. Report stage-stratified sensitivity at fixed specificity.

## Layout
```
app/app.py, app/pathq_pages.py     Streamlit platform
src/                               Phase-1 code + v4_inference.py + clinical_metrics_fix.py
src/pathq/                         pathways, circuit, data, benchmark, simulator, early_detection, report, platform
data/raw, data/omics, data/samples datasets (see NOTICE for licences/attribution)
results/, results/pathq/           all tables and figures
docs/METHODS.md, PITCH.md, HARDWARE.md
tests/test_quantara.py
```
Known limitations: single 114-sample test split in Phase 1; Phase-1 `Sensitivity` columns in older CV/standardized
CSVs still use the benign-positive convention (use `results/clinical_metrics_malignant_positive.csv`);
`train.py` does not retrain V1–V4 (run the `src/` modules if needed; V4 takes ~20 min).

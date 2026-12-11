# SIH 2026 · PS 26139 — idea submission text (honest version)

**Title:** QUANTARA — an explainable, hardware-aware hybrid quantum-classical platform for early disease detection.

**Problem.** High-dimensional, noisy biomedical data (omics, imaging features, EHR) strain classical ML, and hybrid
quantum models are hard to trust: they are rarely benchmarked honestly or explained.

**Solution.** (1) Classical pre-processing and feature engineering; (2) compression to a small qubit register;
(3) trainable variational circuits (V4: 4 qubits; PathQ: 8 pathway qubits) on simulators and noise models;
(4) hybrid head; (5) leakage-free benchmarking against classical baselines with paired statistics;
(6) clinician-facing dashboard with confidence, per-pathway explanations, a clinical safety audit, and upload of
the user's own cohort.

**Innovation.** *PathQ*: one qubit per cancer-hallmark pathway, entangled along pathway crosstalk, with exact
pathway-interaction attribution. Plus an audit that caught a sensitivity-labelling error (V4 true malignant
sensitivity 92.9 %, not 95.8 %) and a rigorous, preregistered-style ablation.

**What we found (we report it plainly).** On real leukaemia data the biology-informed graph did not beat classical
baselines or non-entangled circuits; hand-picked pathways lose information versus PCA. We therefore position PathQ
as an *interpretable, sparse, noise-tolerant* research model and a testbed for when quantum helps — not as an advantage claim.

**Feasibility.** Runs on a laptop; simulators only; ≤ 10 two-qubit couplings; noise and finite-shot tolerant in simulation;
IBM-hardware template provided (untested).

**Impact / roadmap.** Validate on TCGA/GEO tumour-vs-normal and cfDNA-methylation cohorts; stage-stratified sensitivity
at fixed specificity; learn the coupling graph from data; federated training for privacy; hardware runs.

**Tech stack.** Python, PennyLane, scikit-learn, Streamlit, MSigDB Hallmark, matplotlib.

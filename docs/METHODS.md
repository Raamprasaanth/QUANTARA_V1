# Methods

## Data
* **WDBC** (569 × 30, 0 = malignant). 80/20 stratified split, seed 42. Scaler and PCA fit on train only.
* **Golub leukaemia** (48 × 9,020 genes after collapsing probes to symbols by mean). Floor 20 → log2.
* **MSigDB Hallmark v7.0** gene sets; measured genes per chosen set: 114–181 (35 for the 36-gene ANGIO set).
* **PathQ-Sim (synthetic).** Gene-level log2 model: shared pathway-level biological variability (co-expression), tumour
  programme with 8 signed pathway effects scaled by stage (0.5/0.7/0.9/1.0) and mixed in linear space at tumour fraction
  f ∈ {1,2,5,10,25,50,100 %}, plus batch and technical noise. Effect sizes are arbitrary.

## PathQ model
* Pathway score = mean training-z-score of measured member genes (statistics from the training split only).
* Angle = π·sigmoid(z) (train-fit, outlier-safe). 8 qubits, RY encoding.
* L = 2 layers of [IsingZZ(γ) on graph edges → Rot(θ) on every qubit]. Read-out ⟨Z_i⟩ and ⟨Z_iZ_j⟩ on edges.
* Linear head + BCE + L2(0.01); Adam lr 0.08, 80 epochs full batch (64 mini-batch for n>64).
* Graph variants: curated (10 edges), none, ring (8), dense (28), random (10, seeded).
* Explanation: contribution_k = w_k(f_k − mean_train f_k) (additive, exact) and pathway-occlusion (non-additive check).
* Noise: default.mixed with DepolarizingChannel after each layer; shots: default.qubit + `set_shots`.

## Evaluation
* Learning curve: n ∈ {6,10,16,24,32} balanced training patients, 8 random draws each, test = all remaining patients.
  Every model sees identical draws (paired). Baselines fit inside each draw.
* Paired Wilcoxon signed-rank (bio-graph vs each comparator), Holm-corrected within each (n, metric) family.
  With 8 pairs the smallest attainable two-sided p is 0.0078: tests are low-powered.
* Simulator: sensitivity at 95 % specificity (threshold from test-set controls), 4 seeds, 60/40 split.

## Threats to validity
Small n (48); ALL-vs-AML is subtype classification, not early detection; the 8-pathway panel and graph were chosen
a-priori (no label leakage) but not optimised; simulated results reflect the generator's assumptions only;
no hardware runs; Phase-1 test set has 42 positives.

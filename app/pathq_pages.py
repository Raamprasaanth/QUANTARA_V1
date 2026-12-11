"""
Extra QUANTARA pages:  PathQ Omics Lab  and  Clinical Safety Audit.
Imported by app/app.py.  All numbers shown are read from results/ files or
computed live - nothing here is hard-coded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

RESULTS = ROOT_DIR / "results"
PQ = RESULTS / "pathq"


def _img(name: str, caption: str | None = None):
    path = PQ / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"`{name}` not found - run `python train.py pathq` to generate it.")


def _csv(name: str, folder: Path = PQ):
    path = folder / name
    return pd.read_csv(path) if path.exists() else None


# =========================================================================== #
# CLINICAL SAFETY AUDIT
# =========================================================================== #
def render_safety_audit():
    st.markdown("## 🛡️ Clinical Safety Audit")
    st.caption("Sensitivity re-computed with **malignant as the positive (disease) class**.")

    st.warning(
        "**Why this page exists.** QUANTARA labels are `0 = malignant, 1 = benign`. "
        "scikit-learn's `recall_score` and the original V4 `calculate_clinical_metrics` "
        "treat label **1 (benign)** as the positive class, so the reported "
        "'sensitivity' was really the *benign* recall. For early disease detection the "
        "clinically meaningful number is the fraction of **malignant** cases caught."
    )

    corrected = _csv("clinical_metrics_malignant_positive.csv", RESULTS)
    reported = _csv("standardized_final_model_results.csv", RESULTS)
    if corrected is None:
        st.error("Run `python -m src.clinical_metrics_fix` first.")
        return

    view = corrected.copy()
    if reported is not None and "Sensitivity" in reported.columns:
        rep = reported[["Model", "Sensitivity"]].rename(
            columns={"Model": "model", "Sensitivity": "originally_reported_sensitivity"}
        )
        view = view.merge(rep, on="model", how="left")

    show = view[
        [c for c in [
            "model", "originally_reported_sensitivity", "sensitivity_malignant",
            "sensitivity_ci_low", "sensitivity_ci_high", "FN_malignant_missed",
            "specificity", "ppv", "npv",
        ] if c in view.columns]
    ].rename(columns={
        "sensitivity_malignant": "TRUE malignant sensitivity",
        "FN_malignant_missed": "malignant cases missed (of 42)",
    })
    st.dataframe(show.style.format(precision=4), use_container_width=True, hide_index=True)

    chart = view.set_index("model")[
        [c for c in ["originally_reported_sensitivity", "sensitivity_malignant"] if c in view.columns]
    ]
    st.bar_chart(chart, height=320)

    n_mal = int(view.iloc[0]["TP_malignant_caught"] + view.iloc[0]["FN_malignant_missed"])
    st.info(
        f"Held-out test set: **{n_mal} malignant** cases. With this few positives, one missed case "
        "moves sensitivity by ~2.4 points and the 95% Wilson intervals overlap for all models, "
        "so differences between models are **not statistically established** on this split. "
        "This is decision-support research software, **not a diagnostic device**."
    )


# =========================================================================== #
# PATHQ LAB
# =========================================================================== #
@st.cache_resource(show_spinner="Preparing the PathQ leukaemia demo model ...")
def _golub_demo():
    from src.pathq import data as D
    from src.pathq import pathways as P
    from src.pathq.circuit import PathQClassifier

    X, y, ids = D.load_golub()
    scorer = P.PathwayScorer().fit(X)
    S = scorer.transform(X)
    amap = P.AngleMapper().fit(S)
    A = amap.transform(S)
    params_path = PQ / "pathq_bio_model_params.npy"
    if params_path.exists():
        model = PathQClassifier.from_params(P.curated_edges(), np.load(params_path), A)
    else:  # fall back to quick training
        model = PathQClassifier(P.curated_edges(), epochs=100, seed=0).fit(A, y)
    return dict(X=X, y=y, ids=ids, S=S, A=A, model=model, scorer=scorer)


def render_pathq_lab():
    from src.pathq import pathways as P

    st.markdown("## 🧬 PathQ Omics Lab")
    st.caption("Pathway-entangled hybrid quantum screening for high-dimensional biomedical data")

    tabs = st.tabs([
        "1 · Concept", "2 · Real-data benchmark", "3 · Explain a patient",
        "4 · Hardware realism", "5 · Early-detection stress test (SIMULATED)", "6 · Your own cohort",
    ])

    # ---------------------------------------------------------------- 1
    with tabs[0]:
        st.markdown(
            """
**Idea.** Instead of compressing thousands of genes with a blind PCA, PathQ compresses them
into **8 cancer-hallmark pathway scores** (MSigDB Hallmark gene sets) and gives each pathway
**its own qubit**.  ZZ-entangling gates are placed **only between pathways that biologically
cross-talk** (e.g. p53 ↔ apoptosis, glycolysis ↔ angiogenesis).  The circuit read-out
(⟨Z<sub>i</sub>⟩ and ⟨Z<sub>i</sub>Z<sub>j</sub>⟩) feeds a linear head, so **every prediction decomposes
exactly into pathway and pathway-interaction contributions**.
            """,
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.dataframe(
                pd.DataFrame(
                    [dict(qubit=i, name=s, hallmark_set=h.replace("HALLMARK_", ""), cancer_capability=c)
                     for i, (s, h, c) in enumerate(P.PANEL)]
                ),
                hide_index=True, use_container_width=True,
            )
            st.markdown("**Coupling graph (curated crosstalk):** " + ", ".join(
                f"`{a}–{b}`" for a, b in P.CURATED_EDGES_NAMED))
        with c2:
            _img("fig_pathway_interaction_map.png")
        st.caption("Sparse graph = 10 ZZ couplings instead of 28 for all-to-all: shallower, "
                   "hardware-friendlier, and biologically interpretable.")

    # ---------------------------------------------------------------- 2
    with tabs[1]:
        st.markdown(
            "**Real data:** Golub leukaemia (24 ALL / 24 AML, 9,020 genes). With the full cohort every "
            "model saturates, so the meaningful question is **data efficiency** - how well does each "
            "approach do with only *n* labelled patients?  (10 paired random draws per size.)"
        )
        _img("fig_learning_curve.png")
        summ = _csv("learning_curve_summary.csv")
        tests = _csv("learning_curve_paired_tests.csv")
        if summ is not None:
            n_sel = st.select_slider("Training patients (n)", sorted(summ.n_train.unique()),
                                     value=sorted(summ.n_train.unique())[0])
            s = summ[summ.n_train == n_sel].sort_values("auc_mean", ascending=False)
            st.dataframe(
                s[["model", "auc_mean", "auc_ci", "acc_mean", "acc_ci", "repeats"]]
                .rename(columns={"auc_mean": "AUC", "auc_ci": "±95%CI", "acc_mean": "Accuracy",
                                 "acc_ci": "±95%CI (acc)"})
                .style.format(precision=3),
                hide_index=True, use_container_width=True)
        st.markdown("##### Does biology-informed entanglement matter?")
        _img("fig_entanglement_ablation.png")
        if tests is not None:
            with st.expander("Paired significance tests: PathQ bio-graph vs every other model"):
                t = tests.copy()
                st.dataframe(t.style.format(precision=4), hide_index=True, use_container_width=True)
                st.caption("Wilcoxon signed-rank on paired repeats; Holm-adjusted within each "
                           "(n, metric) family.  Read the numbers - no result is assumed.")

    # ---------------------------------------------------------------- 3
    with tabs[2]:
        demo = _golub_demo()
        model, S, A, y, ids = demo["model"], demo["S"], demo["A"], demo["y"], demo["ids"]
        st.markdown("Pick a patient and see **which pathways and pathway interactions** pushed the "
                    "quantum circuit toward AML or ALL.")
        st.caption("Demo model is trained on all 48 samples purely to illustrate explanations - "
                   "performance claims come only from the held-out benchmark in tab 2.")
        pick = st.selectbox("Patient", ids, index=0)
        i = ids.index(pick)
        ex = model.explain(A[i : i + 1])
        p_aml = float(1 / (1 + np.exp(-ex["logit"][0])))
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted", "AML" if p_aml >= 0.5 else "ALL")
        c2.metric("P(AML)", f"{p_aml * 100:.1f}%")
        c3.metric("True label", "AML" if y[i] == 1 else "ALL")
        names = model.feature_names(P.QUBIT_NAMES)
        contrib = pd.Series(ex["contributions"][0], index=names)
        left, right = st.columns(2)
        with left:
            st.markdown("**Pathway contributions** (→ positive pushes to AML)")
            st.bar_chart(contrib.iloc[: P.N_QUBITS], height=280)
        with right:
            st.markdown("**Pathway-interaction contributions** (entangled ⟨Z<sub>i</sub>Z<sub>j</sub>⟩)",
                        unsafe_allow_html=True)
            st.bar_chart(contrib.iloc[P.N_QUBITS :], height=280)
        st.markdown("**Raw pathway activity scores** (mean gene z-score, this cohort)")
        st.dataframe(pd.DataFrame([S[i]], columns=P.QUBIT_NAMES, index=[pick]).style.format(precision=2),
                     use_container_width=True)
        _img("fig_explain_heatmap.png", "All patients: contribution of each pathway (top) and interaction (bottom)")

    # ---------------------------------------------------------------- 4
    with tabs[3]:
        st.markdown("Near-term devices are noisy and sampled with finite shots. The trained circuit is "
                    "re-evaluated under **depolarising gate noise** (density-matrix simulation) and "
                    "**finite measurement shots**, comparing the sparse bio-graph with a dense circuit.")
        _img("fig_noise_robustness.png")
        ns = _csv("noise_summary.csv")
        if ns is not None:
            st.dataframe(ns.style.format(precision=4), hide_index=True, use_container_width=True)
        st.caption("Simulated noise only - no run on physical hardware is claimed. "
                   "`python train.py hardware` shows how to target an IBM backend.")

    # ---------------------------------------------------------------- 5
    with tabs[4]:
        st.error("⚠️ **SYNTHETIC DATA.** This tab uses the *PathQ-Sim* generator, not patients. It "
                 "stress-tests the pipeline under controlled signal dilution and stage effects. "
                 "Nothing here is clinical evidence.")
        st.markdown("Reported metric: **sensitivity at 95 % specificity**, per tumour fraction and "
                    "stage - the way screening tests are judged.")
        _img("fig_sim_early_detection.png")
        for f, title in [("sim_auc_summary.csv", "AUC"), ("sim_sensitivity_by_purity.csv", "By tumour fraction"),
                         ("sim_sensitivity_by_stage.csv", "By stage")]:
            d = _csv(f)
            if d is not None:
                with st.expander(title):
                    st.dataframe(d.style.format(precision=3), hide_index=True, use_container_width=True)

    # ---------------------------------------------------------------- 6
    with tabs[5]:
        st.markdown(
            "Upload **your own public cohort** (e.g. TCGA tumour-vs-normal, a GEO series). Format: "
            "one row per sample, first column = sample id, one column per **gene symbol** "
            "(log-scale expression), plus a `label` column (1 = disease, 0 = control)."
        )
        f = st.file_uploader("Expression CSV", type=["csv"], key="pathq_cohort")
        log_t = st.checkbox("Values are raw counts / intensities (apply log2(x+1))", value=False)
        folds = st.slider("CV folds", 2, 10, 5)
        epochs = st.slider("PathQ training epochs", 20, 150, 60)
        if f is not None:
            try:
                from src.pathq import data as D
                from src.pathq.platform import evaluate_cohort, pathway_coverage

                tmp = ROOT_DIR / "results" / "pathq" / "_upload_tmp.csv"
                tmp.write_bytes(f.getvalue())
                X, y, _ = D.load_expression_csv(tmp, log_transform=log_t)
                st.write(f"Loaded **{X.shape[0]} samples × {X.shape[1]} genes**; "
                         f"{int(y.sum())} disease / {int((1 - y).sum())} control.")
                cov = pathway_coverage(X)
                st.dataframe(cov, hide_index=True, use_container_width=True)
                if st.button("Run cross-validated PathQ vs classical", type="primary"):
                    bar = st.progress(0.0)
                    summary, per_fold, _ = evaluate_cohort(X, y, n_splits=folds, epochs=epochs,
                                                           progress=lambda v: bar.progress(min(1.0, v)))
                    st.success("Done.")
                    st.dataframe(summary.style.format(precision=3), hide_index=True, use_container_width=True)
                    st.download_button("Download per-fold results", per_fold.to_csv(index=False).encode(),
                                       "pathq_cohort_results.csv", "text/csv")
            except Exception as err:  # noqa: BLE001
                st.error("Could not process the uploaded cohort.")
                st.exception(err)
        else:
            st.info("Waiting for a cohort CSV. A ready-made example is in `data/samples/`.")

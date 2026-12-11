"""
Turn raw PathQ result CSVs into tables + figures (results/pathq/).

    python -m src.pathq.report
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import pathways as P
from .benchmark import OUT

warnings.filterwarnings("ignore")

PALETTE = {
    "PathQ | bio-graph (10 ZZ)": "#0b6e99",
    "PathQ | no entanglement": "#8a63d2",
    "PathQ | ring": "#3fa7d6",
    "PathQ | dense (28 ZZ)": "#e2725b",
    "PathQ | random graph (10 ZZ)": "#f0a202",
    "LR | 8 pathway scores": "#2b2b2b",
    "SVM-RBF | 8 pathway scores": "#6b6b6b",
    "LR | blind PCA-8 of genes": "#2e9e5b",
    "LR | all 9,020 genes": "#a05a2c",
    "RandomForest | all genes": "#b5b5b5",
}


def _ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


# --------------------------------------------------------------------------- #
def learning_curve_report():
    f = OUT / "learning_curve_raw.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    summ = (
        df.groupby(["n_train", "model"])
        .agg(acc_mean=("acc", "mean"), acc_ci=("acc", _ci), auc_mean=("auc", "mean"),
             auc_ci=("auc", _ci), bal_acc_mean=("bal_acc", "mean"), repeats=("repeat", "nunique"))
        .reset_index()
    )
    summ.to_csv(OUT / "learning_curve_summary.csv", index=False)

    # paired tests: PathQ bio-graph vs every other model, per n_train (AUC and acc)
    ref = "PathQ | bio-graph (10 ZZ)"
    rows = []
    for n, g in df.groupby("n_train"):
        pv = g.pivot(index="repeat", columns="model", values="auc")
        pa = g.pivot(index="repeat", columns="model", values="acc")
        for other in [m for m in pv.columns if m != ref]:
            for metric, piv in (("auc", pv), ("acc", pa)):
                d = (piv[ref] - piv[other]).dropna()
                try:
                    p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
                except ValueError:
                    p = 1.0
                rows.append(dict(n_train=n, metric=metric, reference=ref, comparator=other,
                                 mean_diff=float(d.mean()), ci95=_ci(d), wilcoxon_p=float(p),
                                 wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum())))
    tests = pd.DataFrame(rows)
    # Holm-style correction is applied within each (n_train, metric) family
    tests["p_holm"] = np.nan
    for (_, _), idx in tests.groupby(["n_train", "metric"]).groups.items():
        p = tests.loc[idx, "wilcoxon_p"].values
        order = np.argsort(p)
        m = len(p)
        adj = np.empty(m)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, (m - rank) * p[i])
            adj[i] = min(1.0, run)
        tests.loc[idx, "p_holm"] = adj
    tests.to_csv(OUT / "learning_curve_paired_tests.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharex=True)
    for ax, metric, title in zip(axes, ["auc", "acc"], ["ROC-AUC", "Accuracy"]):
        for model, g in summ.groupby("model"):
            g = g.sort_values("n_train")
            style = "--" if not model.startswith("PathQ") else "-"
            ax.errorbar(g.n_train, g[f"{metric}_mean"], yerr=g[f"{metric}_ci"], label=model,
                        color=PALETTE.get(model), ls=style, marker="o", ms=4, lw=1.8, capsize=2, alpha=0.9)
        ax.set_xlabel("Labelled training patients (balanced)")
        ax.set_ylabel(title + " on held-out patients")
        ax.set_title(f"{title} vs training-set size (Golub leukaemia, mean ± 95% CI)")
        _style(ax)
    axes[1].legend(fontsize=8, loc="lower right", frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_learning_curve.png", dpi=170)
    plt.close(fig)

    # ablation-only figure (entanglement topology)
    abl = [m for m in summ.model.unique() if m.startswith("PathQ")]
    fig, ax = plt.subplots(figsize=(8, 5))
    for m in abl:
        g = summ[summ.model == m].sort_values("n_train")
        ax.errorbar(g.n_train, g.auc_mean, yerr=g.auc_ci, label=m, color=PALETTE.get(m), marker="o",
                    lw=2, capsize=2)
    ax.set_xlabel("Labelled training patients (balanced)")
    ax.set_ylabel("ROC-AUC (held-out)")
    ax.set_title("Does entanglement topology matter?  (same circuit, different coupling graph)")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_entanglement_ablation.png", dpi=170)
    plt.close(fig)
    return summ, tests


# --------------------------------------------------------------------------- #
def explain_report():
    f = OUT / "explain_mean_contribution_by_class.csv"
    if not f.exists():
        return
    m = pd.read_csv(f, index_col=0)
    per = pd.read_csv(OUT / "explain_contributions_per_sample.csv", index_col=0)
    labels = per.pop("label")

    # 1) pathway graph coloured by AML-vs-ALL contribution
    edges = P.curated_edges()
    ang = np.linspace(0, 2 * np.pi, P.N_QUBITS, endpoint=False) + np.pi / 2
    pos = np.c_[np.cos(ang), np.sin(ang)]
    fig, ax = plt.subplots(figsize=(7.4, 7.2))
    edge_names = [f"{P.QUBIT_NAMES[i]}~{P.QUBIT_NAMES[j]}" for i, j in edges]
    ev = np.array([m.loc[n, "AML_minus_ALL"] for n in edge_names])
    emax = max(abs(ev).max(), 1e-9)
    for (i, j), v in zip(edges, ev):
        ax.plot(*zip(pos[i], pos[j]), color="#c0392b" if v > 0 else "#2471a3",
                lw=1.5 + 9 * abs(v) / emax, alpha=0.75, solid_capstyle="round", zorder=1)
    nv = np.array([m.loc[n, "AML_minus_ALL"] for n in P.QUBIT_NAMES])
    nmax = max(abs(nv).max(), 1e-9)
    ax.scatter(pos[:, 0], pos[:, 1], s=2700 + 2300 * abs(nv) / nmax,
               c=["#c0392b" if v > 0 else "#2471a3" for v in nv], edgecolor="white", lw=2, zorder=2, alpha=0.95)
    for k, n in enumerate(P.QUBIT_NAMES):
        ax.text(*pos[k], n, ha="center", va="center", color="white", fontsize=8.5, fontweight="bold", zorder=3)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.axis("off")
    ax.set_title("PathQ pathway-interaction map\nnode/edge size = contribution to AML-vs-ALL logit "
                 "(red → AML, blue → ALL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pathway_interaction_map.png", dpi=170)
    plt.close(fig)

    # 2) contribution heat-map (samples x features), sorted by class
    order = np.argsort(labels.values, kind="stable")
    fig, ax = plt.subplots(figsize=(11, 6.2))
    lim = np.abs(per.values).max()
    im = ax.imshow(per.values[order].T, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_yticks(range(per.shape[1]))
    ax.set_yticklabels(per.columns, fontsize=8)
    ax.set_xticks([])
    n_all = int((labels == "ALL").sum())
    ax.axvline(n_all - 0.5, color="k", lw=1.2)
    ax.text(n_all / 2, -0.9, "ALL", ha="center", fontsize=10, fontweight="bold")
    ax.text(n_all + (len(labels) - n_all) / 2, -0.9, "AML", ha="center", fontsize=10, fontweight="bold")
    ax.axhline(P.N_QUBITS - 0.5, color="k", lw=1.2, ls=":")
    ax.set_title("Per-patient logit contribution of each pathway (top) and pathway interaction (bottom)")
    fig.colorbar(im, ax=ax, label="contribution to logit (→ AML)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_explain_heatmap.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def noise_report():
    f = OUT / "noise_raw.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    summ = (df.groupby(["kind", "level", "model"])
            .agg(acc=("acc", "mean"), acc_ci=("acc", _ci), auc=("auc", "mean"),
                 mean_abs_dp=("mean_abs_dp", "mean"), repeats=("repeat", "nunique")).reset_index())
    summ.to_csv(OUT / "noise_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    cols = {"bio-graph (10 ZZ)": "#0b6e99", "dense (28 ZZ)": "#e2725b"}
    ideal = summ[summ.kind == "ideal"].set_index("model")
    dep = summ[summ.kind == "depolarising"]
    for model, c in cols.items():
        g = dep[dep.model == model].sort_values("level")
        x = [0.0] + list(g.level)
        y = [ideal.loc[model, "acc"]] + list(g.acc)
        axes[0].plot(x, y, marker="o", color=c, lw=2, label=model)
    axes[0].set_xlabel("Depolarising error rate per qubit per layer")
    axes[0].set_ylabel("Accuracy (held-out)")
    axes[0].set_title("Robustness to gate noise (density-matrix simulation)")
    axes[0].legend(frameon=False)
    sh = summ[summ.kind == "shots"]
    for model, c in cols.items():
        g = sh[sh.model == model].sort_values("level")
        axes[1].plot(g.level, g.mean_abs_dp, marker="o", color=c, lw=2, label=model)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Measurement shots per circuit")
    axes[1].set_ylabel("Mean |Δ probability| vs exact")
    axes[1].set_title("Finite-shot sampling error")
    for a in axes:
        _style(a)
    fig.tight_layout()
    fig.savefig(OUT / "fig_noise_robustness.png", dpi=170)
    plt.close(fig)


# --------------------------------------------------------------------------- #
def sim_report():
    fb, fs, fa = (OUT / "sim_sensitivity_by_purity_raw.csv", OUT / "sim_sensitivity_by_stage_raw.csv",
                  OUT / "sim_auc_raw.csv")
    if not fb.exists():
        return
    b, s, a = pd.read_csv(fb), pd.read_csv(fs), pd.read_csv(fa)
    sb = (b.groupby(["model", "purity"]).sens_at_95spec.agg(["mean", _ci]).reset_index()
          .rename(columns={"mean": "sens_at_95spec", "_ci": "ci95"}))
    ss = (s.groupby(["model", "stage"]).sens_at_95spec.agg(["mean", _ci]).reset_index()
          .rename(columns={"mean": "sens_at_95spec", "_ci": "ci95"}))
    sa = a.groupby("model").auc.agg(["mean", _ci]).reset_index().rename(columns={"mean": "auc", "_ci": "ci95"})
    sb.to_csv(OUT / "sim_sensitivity_by_purity.csv", index=False)
    ss.to_csv(OUT / "sim_sensitivity_by_stage.csv", index=False)
    sa.to_csv(OUT / "sim_auc_summary.csv", index=False)
    pal = {"PathQ | bio-graph": "#0b6e99", "PathQ | no entanglement": "#8a63d2",
           "LR | 8 pathway scores": "#2b2b2b", "LR | blind PCA-8 of genes": "#2e9e5b", "LR | all genes": "#a05a2c"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for m, g in sb.groupby("model"):
        g = g.sort_values("purity")
        axes[0].errorbar(g.purity * 100, g.sens_at_95spec, yerr=g.ci95, marker="o", label=m,
                         color=pal.get(m), lw=2, capsize=2, ls="-" if m.startswith("PathQ") else "--")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Tumour fraction (% of sample; log scale)")
    axes[0].set_ylabel("Sensitivity at 95% specificity")
    axes[0].set_title("Limit of detection vs tumour fraction  [SYNTHETIC DATA]")
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend(fontsize=8, frameon=False)
    stages = ["I", "II", "III", "IV"]
    w = 0.16
    for k, (m, g) in enumerate(ss.groupby("model")):
        g = g.set_index("stage").loc[stages]
        axes[1].bar(np.arange(4) + (k - 2) * w, g.sens_at_95spec, w, yerr=g.ci95, label=m,
                    color=pal.get(m), capsize=2)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([f"Stage {x}" for x in stages])
    axes[1].set_ylabel("Sensitivity at 95% specificity")
    axes[1].set_title("Sensitivity by stage  [SYNTHETIC DATA]")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        _style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sim_early_detection.png", dpi=170)
    plt.close(fig)


def make_all():
    learning_curve_report()
    explain_report()
    noise_report()
    sim_report()


if __name__ == "__main__":
    make_all()
    print("figures + tables written to", OUT)

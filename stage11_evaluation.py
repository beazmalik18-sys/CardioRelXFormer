"""
STAGE 11: PERFORMANCE EVALUATION
Per class : precision, recall (sensitivity), specificity, F1, one-vs-rest ROC-AUC
Overall   : accuracy, macro / weighted F1, macro / weighted ROC-AUC, Matthews corr. coef.

Output : workdir/stage11/per_class_metrics.csv / .md
         workdir/stage11/overall_metrics.csv / .md
         workdir/stage11/figures/performance_metrics.png
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, matthews_corrcoef, f1_score)

from ecg_pipeline.common import stage_dir, fig_dir
from stage08_classifier import prepare_data, load_trained_model
from stage10_prediction import predict_probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("===== STAGE 11: PERFORMANCE EVALUATION =====")
    X, y, classes, tr, va, te, _ = prepare_data()
    model, cfg = load_trained_model(device)
    n = len(classes)
    probs = predict_probs(model, X, te, device)
    pred, true = probs.argmax(1), y[te]

    prec, rec, f1, sup = precision_recall_fscore_support(true, pred, labels=range(n), zero_division=0)
    cm = confusion_matrix(true, pred, labels=range(n))
    spec, aucs = np.zeros(n), np.full(n, np.nan)
    for k in range(n):
        tp = cm[k, k]; fn = cm[k].sum() - tp; fp = cm[:, k].sum() - tp; tn = cm.sum() - tp - fn - fp
        spec[k] = tn / (tn + fp) if tn + fp else 0.0
        if 0 < (true == k).sum() < len(true):
            aucs[k] = roc_auc_score(true == k, probs[:, k])
    ok = ~np.isnan(aucs)
    per = pd.DataFrame({"Class": classes, "Support": sup, "Precision": prec, "Recall (Sensitivity)": rec,
                        "Specificity": spec, "F1-Score": f1, "ROC-AUC": aucs}).round(4)
    overall = pd.DataFrame({"Metric": ["Accuracy", "Macro F1", "Weighted F1", "Macro ROC-AUC",
                                       "Weighted ROC-AUC", "Matthews Correlation Coefficient (MCC)"],
                            "Value": [accuracy_score(true, pred),
                                      f1_score(true, pred, average="macro", labels=range(n), zero_division=0),
                                      f1_score(true, pred, average="weighted", labels=range(n), zero_division=0),
                                      aucs[ok].mean(), np.average(aucs[ok], weights=sup[ok]),
                                      matthews_corrcoef(true, pred)]}).round(4)

    out = stage_dir(11)
    per.to_csv(os.path.join(out, "per_class_metrics.csv"), index=False)
    overall.to_csv(os.path.join(out, "overall_metrics.csv"), index=False)
    with open(os.path.join(out, "per_class_metrics.md"), "w") as f:
        f.write(per.to_markdown(index=False, floatfmt=".4f"))
    with open(os.path.join(out, "overall_metrics.md"), "w") as f:
        f.write(overall.to_markdown(index=False, floatfmt=".4f"))
    print(per.to_string(index=False)); print(); print(overall.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["Precision", "Recall (Sensitivity)", "Specificity", "F1-Score", "ROC-AUC"]
    colors = ["#1E40AF", "#065F46", "#7C2D12", "#7F1D1D", "#4C1D95"]
    xs = np.arange(n); w = 0.15
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, m in enumerate(metrics):
        ax.bar(xs + i * w, per[m].fillna(0), w, label=m, color=colors[i])
    ax.set_xticks(xs + w * 2); ax.set_xticklabels(classes); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    o = dict(zip(overall.Metric, overall.Value))
    ax.set_title(f"Per-class performance (Accuracy={o['Accuracy']:.3f}, Macro F1={o['Macro F1']:.3f}, "
                 f"MCC={o['Matthews Correlation Coefficient (MCC)']:.3f}, Macro AUC={o['Macro ROC-AUC']:.3f})",
                 fontweight="bold")
    ax.legend(loc="lower right", ncol=3, fontsize=9); ax.grid(axis="y", color="#DDDDDD"); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(11), "performance_metrics.png"), dpi=200); plt.close()
    print(f"Stage 11 complete -> {out}")


if __name__ == "__main__":
    main()

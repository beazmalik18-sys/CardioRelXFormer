"""
STAGE 11: PERFORMANCE EVALUATION (paper Sections 5.2-5.3, Tables 1-3)
Per class : precision, recall (sensitivity), specificity, F1, one-vs-rest ROC-AUC
Overall   : accuracy, macro / weighted F1, macro / weighted ROC-AUC, Matthews corr. coef. (MCC)

Output : workdir/stage11/per_class_metrics.csv / .md
         workdir/stage11/overall_metrics.csv / .md
         workdir/stage11/figures/performance_metrics.png
"""
import os

import numpy as np
import pandas as pd

from ecg_pipeline.common import stage_dir, fig_dir
from ecg_pipeline.train import load_stage8, predict_probs, compute_metrics


def main():
    print("===== STAGE 11: PERFORMANCE EVALUATION =====")
    model, inp, cfg = load_stage8()
    classes, te = inp["classes"], inp["test"]
    probs = predict_probs(model, inp, te)
    per, overall, cm = compute_metrics(inp["y"][te], probs, classes)
    ov = pd.DataFrame({"Metric": list(overall), "Value": list(overall.values())})

    out = stage_dir(11)
    per.to_csv(os.path.join(out, "per_class_metrics.csv"), index=False)
    ov.to_csv(os.path.join(out, "overall_metrics.csv"), index=False)
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(os.path.join(out, "confusion_matrix.csv"))
    with open(os.path.join(out, "per_class_metrics.md"), "w") as f:
        f.write(per.to_markdown(index=False, floatfmt=".4f"))
    with open(os.path.join(out, "overall_metrics.md"), "w") as f:
        f.write(ov.to_markdown(index=False, floatfmt=".4f"))
    print(f"Model: {cfg['model']}  |  test records: {len(te)}\n")
    print(per.to_string(index=False)); print(); print(ov.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    metrics = ["Precision", "Recall (Sensitivity)", "Specificity", "F1-Score", "ROC-AUC"]
    colors = ["#1E40AF", "#065F46", "#7C2D12", "#7F1D1D", "#4C1D95"]
    n = len(classes); xs = np.arange(n); w = 0.15
    fig, ax = plt.subplots(figsize=(13, 6))
    for i, m in enumerate(metrics):
        ax.bar(xs + i * w, per[m].fillna(0), w, label=m, color=colors[i])
    ax.set_xticks(xs + w * 2); ax.set_xticklabels(classes); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title(f"Per-class performance (Accuracy={overall['Accuracy']:.3f}, Macro F1={overall['Macro F1']:.3f}, "
                 f"MCC={overall['MCC']:.3f}, Macro AUC={overall['Macro ROC-AUC']:.3f})", fontweight="bold")
    ax.legend(loc="lower right", ncol=3, fontsize=9); ax.grid(axis="y", color="#DDDDDD"); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(11), "performance_metrics.png"), dpi=200); plt.close()
    print(f"Stage 11 complete -> {out}")


if __name__ == "__main__":
    main()

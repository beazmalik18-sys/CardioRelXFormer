"""
ABLATION STUDY (paper Section 5.5, Tables 5-6)
Adds the framework components one at a time and trains/evaluates each variant on the same
split, with the same training settings as Stage 8:

  config             input signal          VMD IMFs   GAT feature branch   Transformer
  cnn                raw (Stage 1)            -              -                  -
  cnn_dwt            DWT (Stage 2)            -              -                  -
  cnn_dwt_vmd        DWT (Stage 2)            yes            -                  -
  cnn_dwt_vmd_gat    DWT (Stage 2)            yes            yes                -
  full               DWT (Stage 2)            yes            yes                yes   (= CardioRelXFormer)

Without the Transformer the CNN tokens (and GAT feature tokens) are mean-pooled and concatenated.
Needs Stages 1-7 (Stage 1 raw signals for the 'cnn' config).

Output : workdir/ablation/ablation_results.csv / .md, per-config folders with best_model.pt
         workdir/ablation/figures/ablation_results.png

Usage:  python ablation_study.py            (15 epochs, as Stage 8)
        python ablation_study.py --configs cnn_dwt full
"""
import argparse
import os

import pandas as pd

from ecg_pipeline.common import WORKDIR, set_seed
from ecg_pipeline.data import load_classifier_inputs
from ecg_pipeline.models import build_classifier
from ecg_pipeline.train import train_model, predict_probs, compute_metrics

CONFIGS = {
    "cnn":             dict(label="CNN",                       signal="raw", vmd=False, gat=False, tf=False),
    "cnn_dwt":         dict(label="CNN + DWT",                 signal="dwt", vmd=False, gat=False, tf=False),
    "cnn_dwt_vmd":     dict(label="CNN + DWT + VMD",           signal="dwt", vmd=True,  gat=False, tf=False),
    "cnn_dwt_vmd_gat": dict(label="CNN + DWT + VMD + GAT",     signal="dwt", vmd=True,  gat=True,  tf=False),
    "full":            dict(label="Complete framework",        signal="dwt", vmd=True,  gat=True,  tf=True),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    root = os.path.join(WORKDIR, "ablation"); os.makedirs(os.path.join(root, "figures"), exist_ok=True)
    print("===== ABLATION STUDY =====")
    rows = []
    for name in args.configs:
        c = CONFIGS[name]
        print(f"\n---- {c['label']} ({name}) ----")
        set_seed()
        try:
            inp = load_classifier_inputs(c["signal"], c["vmd"], c["gat"])
        except FileNotFoundError as e:
            print(f"  skipped: {e}")
            continue
        model = build_classifier("cardiorelxformer", len(inp["classes"]), in_channels=inp["X"].shape[1],
                                 edge_index=inp["edge_index"], n_feat_nodes=len(inp["feature_names"]),
                                 use_gat=c["gat"], use_transformer=c["tf"])
        out = os.path.join(root, name); os.makedirs(out, exist_ok=True)
        model, hist = train_model(model, inp, out, args.epochs, args.lr, 1e-4, args.batch_size)
        hist.to_csv(os.path.join(out, "history.csv"), index=False)
        per, overall, _ = compute_metrics(inp["y"][inp["test"]], predict_probs(model, inp, inp["test"]),
                                          inp["classes"])
        per.to_csv(os.path.join(out, "per_class_metrics.csv"), index=False)
        rows.append({"Configuration": c["label"], "Accuracy (%)": round(100 * overall["Accuracy"], 2),
                     "Macro F1": overall["Macro F1"], "Macro ROC-AUC": overall["Macro ROC-AUC"],
                     "MCC": overall["MCC"]})
        print(rows[-1])
        pd.DataFrame(rows).to_csv(os.path.join(root, "ablation_results.csv"), index=False)

    res = pd.DataFrame(rows)
    with open(os.path.join(root, "ablation_results.md"), "w") as f:
        f.write(res.to_markdown(index=False, floatfmt=".4f"))
    print("\n" + res.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    ms = ["Macro F1", "Macro ROC-AUC"]
    xs = np.arange(len(res)); w = 0.25
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(xs - w, res["Accuracy (%)"] / 100, w, label="Accuracy", color="#1E40AF")
    for i, m in enumerate(ms):
        ax.bar(xs + i * w, res[m], w, label=m, color=["#065F46", "#7C2D12"][i])
    ax.set_xticks(xs); ax.set_xticklabels(res["Configuration"], rotation=15)
    ax.set_ylim(0, 1.05); ax.legend(); ax.grid(axis="y", alpha=0.3)
    ax.set_title("Ablation study", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(root, "figures", "ablation_results.png"), dpi=200); plt.close()
    print(f"Ablation complete -> {root}")


if __name__ == "__main__":
    main()

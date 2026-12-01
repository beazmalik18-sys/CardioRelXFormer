"""
STAGE 9: EXPLAINABLE AI - SHAP
Uses shap.GradientExplainer (expected gradients, paper Eq. 19-20) on the trained
Stage 8 model. Background = random training records; explained = random test records.
Each SHAP value is the contribution of one (lead, time-sample) input to one class logit.

Output : workdir/stage09/shap_values.npy   (classes, n_explain, 12, 5000)
         workdir/stage09/lead_importance.csv (global + per-class mean |SHAP| per lead)
         workdir/stage09/figures/fig13a_lead_importance.png
         workdir/stage09/figures/fig13b_shap_waveform_overlay.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from ecg_pipeline.common import stage_dir, fig_dir, LEAD_NAMES, set_seed, SEED
from stage08_classifier import prepare_data, load_trained_model


def to_class_first(sv, n_classes):
    """Normalise SHAP output to shape (classes, N, 12, L) across shap versions."""
    if isinstance(sv, list):
        return np.stack(sv, 0)
    sv = np.asarray(sv)
    if sv.ndim == 4 and sv.shape[-1] == n_classes:
        return np.moveaxis(sv, -1, 0)
    return sv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_background", type=int, default=50)
    ap.add_argument("--n_explain", type=int, default=30)
    ap.add_argument("--nsamples", type=int, default=100, help="gradient samples per explained record")
    args = ap.parse_args()
    set_seed()
    import shap

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("===== STAGE 9: SHAP EXPLAINABILITY =====")
    X, y, classes, tr, va, te, data = prepare_data()
    model, cfg = load_trained_model(device)
    n_classes = len(classes)
    rng = np.random.default_rng(SEED)
    bg_idx = rng.choice(tr, min(args.n_background, len(tr)), replace=False)
    # explain a class-balanced sample of the test set (so rare classes appear)
    ex_idx = np.concatenate([rng.permutation(te[y[te] == c])[:max(1, args.n_explain // n_classes)]
                             for c in range(n_classes) if (y[te] == c).any()])

    bg = torch.from_numpy(X[bg_idx]).to(device)
    xe = torch.from_numpy(X[ex_idx]).to(device)
    explainer = shap.GradientExplainer(model, bg)
    sv = to_class_first(explainer.shap_values(xe, nsamples=args.nsamples), n_classes)
    out = stage_dir(9)
    np.save(os.path.join(out, "shap_values.npy"), sv.astype(np.float32))
    np.save(os.path.join(out, "explained_indices.npy"), ex_idx)

    glob = np.abs(sv).mean(axis=(0, 1, 3))                   # (12,)
    per_class = np.abs(sv).mean(axis=(1, 3))                  # (C, 12)
    tbl = pd.DataFrame({"lead": LEAD_NAMES, "global": glob,
                        **{c: per_class[k] for k, c in enumerate(classes)}})
    tbl.to_csv(os.path.join(out, "lead_importance.csv"), index=False)
    print(tbl.sort_values("global", ascending=False).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = np.argsort(glob)[::-1]
    names = np.array(LEAD_NAMES)[order]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].bar(names, glob[order], color="steelblue")
    axes[0].set_title("Global lead importance"); axes[0].set_ylabel("Mean |SHAP value|")
    xpos = np.arange(12); wd = 0.8 / n_classes
    for k, c in enumerate(classes):
        axes[1].bar(xpos + k * wd, per_class[k][order], wd, label=c)
    axes[1].set_xticks(xpos + wd * (n_classes - 1) / 2); axes[1].set_xticklabels(names)
    axes[1].set_title("Per-class lead importance"); axes[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(9), "fig13a_lead_importance.png"), dpi=200); plt.close()

    with torch.no_grad():
        prob = torch.softmax(model(xe), 1).cpu().numpy()
    best = int(prob.max(1).argmax()); pc = int(prob[best].argmax()); tc = int(y[ex_idx[best]])
    s = sv[pc, best]; sig = X[ex_idx[best]]
    lead = int(np.abs(s).mean(1).argmax())
    fs = float(data["fs"][ex_idx[best]]); t = np.arange(sig.shape[1]) / fs
    vmax = np.abs(s[lead]).max() + 1e-9
    from matplotlib.collections import LineCollection
    pts = np.stack([t, sig[lead]], 1).reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="bwr",
                        norm=plt.Normalize(-vmax, vmax), linewidth=1.4)
    lc.set_array(s[lead][:-1])
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.add_collection(lc); ax.autoscale()
    fig.colorbar(lc, ax=ax, pad=0.01, label="SHAP value")
    ax.set_title(f"Lead {LEAD_NAMES[lead]} | True: {classes[tc]} | Predicted: {classes[pc]} "
                 f"({prob[best, pc]:.1%} confidence)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (normalized)")
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(9), "fig13b_shap_waveform_overlay.png"), dpi=200); plt.close()
    print(f"Stage 9 complete -> {out}")


if __name__ == "__main__":
    main()

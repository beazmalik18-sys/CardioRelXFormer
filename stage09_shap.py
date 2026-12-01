"""
STAGE 9: EXPLAINABLE AI - SHAP (paper Section 4.9, Eq. 19-20, Fig. 13)
shap.GradientExplainer (expected gradients) on the trained Stage 8 model.
Background = random training records; explained = class-balanced sample of test records.

For CardioRelXFormer both inputs are explained:
  * signal input  -> importance of every lead (global and per class) and of every time sample
  * feature input -> importance of each of the 15 mRMR features (global and per class)

Output : workdir/stage09/shap_signal.npy        (classes, n_explain, channels, 5000)
         workdir/stage09/shap_features.npy      (classes, n_explain, n_features)
         workdir/stage09/lead_importance.csv, feature_importance.csv
         workdir/stage09/figures/fig13a_lead_importance.png
         workdir/stage09/figures/fig13b_shap_waveform_overlay.png
         workdir/stage09/figures/fig13c_feature_importance.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ecg_pipeline.common import stage_dir, fig_dir, LEAD_NAMES, set_seed, SEED
from ecg_pipeline.train import load_stage8


class _SignalOnly(nn.Module):
    def __init__(self, m):
        super().__init__(); self.m = m

    def forward(self, x):
        return self.m(x)


def class_first(a, n_classes):
    """Put the class axis first, whatever layout the installed shap version returns."""
    a = np.asarray(a)
    return np.moveaxis(a, -1, 0) if a.shape[-1] == n_classes and a.ndim >= 3 else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_background", type=int, default=50)
    ap.add_argument("--n_explain", type=int, default=30)
    ap.add_argument("--nsamples", type=int, default=100, help="gradient samples per explained record")
    args = ap.parse_args()
    set_seed()
    import shap

    print("===== STAGE 9: SHAP EXPLAINABILITY =====")
    model, inp, cfg = load_stage8()
    dev = next(model.parameters()).device
    X, F, y, classes = inp["X"], inp["F"], inp["y"], inp["classes"]
    tr, te = inp["train"], inp["test"]
    nC = len(classes)
    rng = np.random.default_rng(SEED)
    bg = rng.choice(tr, min(args.n_background, len(tr)), replace=False)
    ex = np.concatenate([rng.permutation(te[y[te] == c])[:max(1, args.n_explain // nC)]
                         for c in range(nC) if (y[te] == c).any()])

    t = lambda a, i: torch.from_numpy(a[i]).to(dev)
    if F is not None:
        explainer = shap.GradientExplainer(model, [t(X, bg), t(F, bg)])
        sv = explainer.shap_values([t(X, ex), t(F, ex)], nsamples=args.nsamples)
        if isinstance(sv, list) and len(sv) == nC and isinstance(sv[0], list):   # old shap: [class][input]
            sv_x = np.stack([s[0] for s in sv]); sv_f = np.stack([s[1] for s in sv])
        else:                                                                     # new shap: [input]
            sv_x, sv_f = class_first(sv[0], nC), class_first(sv[1], nC)
    else:
        explainer = shap.GradientExplainer(_SignalOnly(model), t(X, bg))
        sv = explainer.shap_values(t(X, ex), nsamples=args.nsamples)
        sv_x = np.stack(sv) if isinstance(sv, list) else class_first(sv, nC)
        sv_f = None

    out = stage_dir(9)
    np.save(os.path.join(out, "shap_signal.npy"), sv_x.astype(np.float32))
    np.save(os.path.join(out, "explained_indices.npy"), ex)
    ch_names = LEAD_NAMES + [f"IMF{k + 1}" for k in range(sv_x.shape[2] - 12)]
    glob = np.abs(sv_x).mean(axis=(0, 1, 3)); per = np.abs(sv_x).mean(axis=(1, 3))
    lead_tbl = pd.DataFrame({"channel": ch_names, "global": glob, **{c: per[k] for k, c in enumerate(classes)}})
    lead_tbl.to_csv(os.path.join(out, "lead_importance.csv"), index=False)
    print(lead_tbl.sort_values("global", ascending=False).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    def grouped_bars(tbl, name_col, title_g, title_c, path, horizontal=False):
        order = np.argsort(tbl["global"].values)[::-1]
        names = tbl[name_col].values[order]
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        axes[0].bar(names, tbl["global"].values[order], color="steelblue")
        axes[0].set_title(title_g, fontweight="bold"); axes[0].set_ylabel("Mean |SHAP value|")
        axes[0].tick_params(axis="x", rotation=60)
        xs = np.arange(len(names)); w = 0.8 / nC
        for k, c in enumerate(classes):
            axes[1].bar(xs + k * w, tbl[c].values[order], w, label=c)
        axes[1].set_xticks(xs + w * (nC - 1) / 2); axes[1].set_xticklabels(names, rotation=60, ha="right")
        axes[1].set_title(title_c, fontweight="bold"); axes[1].legend(fontsize=8)
        plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()

    grouped_bars(lead_tbl, "channel", "Global lead importance", "Class-wise lead importance",
                 os.path.join(fig_dir(9), "fig13a_lead_importance.png"))

    if sv_f is not None:
        np.save(os.path.join(out, "shap_features.npy"), sv_f.astype(np.float32))
        fg = np.abs(sv_f).mean(axis=(0, 1)); fp = np.abs(sv_f).mean(axis=1)
        feat_tbl = pd.DataFrame({"feature": inp["feature_names"], "global": fg,
                                 **{c: fp[k] for k, c in enumerate(classes)}})
        feat_tbl.to_csv(os.path.join(out, "feature_importance.csv"), index=False)
        print(feat_tbl.sort_values("global", ascending=False).to_string(index=False))
        grouped_bars(feat_tbl, "feature", "Global ECG feature importance", "Class-wise ECG feature importance",
                     os.path.join(fig_dir(9), "fig13c_feature_importance.png"))

    # individual explanation (Fig. 13): the most confident correctly predicted NORM record
    # (falls back to the most confident explained record if there is none)
    with torch.no_grad():
        prob = torch.softmax(model(t(X, ex), t(F, ex) if F is not None else None), 1).cpu().numpy()
    conf = prob.max(1).copy()
    if "NORM" in classes:
        k = classes.index("NORM")
        norm_ok = (prob.argmax(1) == k) & (y[ex] == k)
        if norm_ok.any():
            conf[~norm_ok] = -1
    b = int(conf.argmax()); pc = int(prob[b].argmax()); tc = int(y[ex[b]])
    s = sv_x[pc, b][:12]; sig = X[ex[b]][:12]
    lead = int(np.abs(s).mean(1).argmax())
    fs = float(inp["meta"]["fs"][ex[b]]); tt = np.arange(sig.shape[1]) / fs
    vmax = np.abs(s[lead]).max() + 1e-12
    pts = np.stack([tt, sig[lead]], 1).reshape(-1, 1, 2)
    lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="bwr",
                        norm=plt.Normalize(-vmax, vmax), linewidth=1.4)
    lc.set_array(s[lead][:-1])
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.add_collection(lc); ax.autoscale()
    fig.colorbar(lc, ax=ax, pad=0.01, label="SHAP value")
    ax.set_title(f"Lead {LEAD_NAMES[lead]} | True: {classes[tc]} | Predicted: {classes[pc]} "
                 f"({prob[b, pc]:.1%} confidence)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (normalized)")
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(9), "fig13b_shap_waveform_overlay.png"), dpi=200); plt.close()
    print(f"Stage 9 complete -> {out}")


if __name__ == "__main__":
    main()

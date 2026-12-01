"""
STAGE 6: FEATURE SELECTION - Minimum Redundancy Maximum Relevance (mRMR)
Greedy selection of K = 15 features maximising  relevance - mean redundancy.

  --method mi      (default; paper Eq. 12-14)
        relevance  = I(f; C)      mutual information between feature and class label
        redundancy = mean I(f; s) mutual information with already-selected features
  --method legacy  (unsupervised variant, no class labels)
        relevance  = min-max scaled variance of the z-scored feature
        redundancy = mean |Pearson correlation| with already-selected features
        NOTE: after z-scoring every variance is 1, so this relevance is ~0 for all
        features and the selection is driven by redundancy only. Kept for reference.

Only the training split (workdir/split.npz, shared with Stage 8) is used to rank features.

Input  : workdir/stage05/ECG_Stage5_Features.csv
Output : workdir/stage06/ECG_Stage6_Selected_Features.csv  (record_idx, label, 15 features)
         workdir/stage06/mrmr_ranking.csv
         workdir/stage06/figures/fig10_mrmr_ranking.png
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from ecg_pipeline.common import stage_dir, fig_dir, SEED
from ecg_pipeline.data import get_split

EXCLUDE = ["record_idx", "label", "n_beats"]


def mrmr_mi(X, y, k):
    rel = pd.Series(mutual_info_classif(X.values, y, random_state=SEED), index=X.columns)
    selected, remaining = [rel.idxmax()], [c for c in X.columns if c != rel.idxmax()]
    red_cache = {}
    scores = {selected[0]: (rel[selected[0]], 0.0)}
    while len(selected) < k and remaining:
        s = selected[-1]
        mi = mutual_info_regression(X[remaining].values, X[s].values, random_state=SEED)
        for f, v in zip(remaining, mi):
            red_cache.setdefault(f, []).append(v)
        best = max(remaining, key=lambda f: rel[f] - np.mean(red_cache[f]))
        scores[best] = (rel[best], float(np.mean(red_cache[best])))
        selected.append(best); remaining.remove(best)
    return selected, rel, scores


def mrmr_legacy(X, k):
    Z = (X - X.mean()) / X.std()
    var = Z.var()
    rel = (var - var.min()) / (var.max() - var.min() + 1e-12)
    corr = Z.corr().abs()
    selected = [rel.idxmax()]; remaining = [c for c in X.columns if c != selected[0]]
    scores = {selected[0]: (rel[selected[0]], 0.0)}
    while len(selected) < k and remaining:
        sc = {f: rel[f] - corr.loc[f, selected].mean() for f in remaining}
        best = max(sc, key=sc.get)
        scores[best] = (rel[best], float(corr.loc[best, selected].mean()))
        selected.append(best); remaining.remove(best)
    return selected, rel, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["mi", "legacy"], default="mi")
    ap.add_argument("--k", type=int, default=15)
    args = ap.parse_args()

    print(f"===== STAGE 6: FEATURE SELECTION (mRMR, method={args.method}) =====")
    df = pd.read_csv(os.path.join(stage_dir(5), "ECG_Stage5_Features.csv"))
    feats = [c for c in df.columns if c not in EXCLUDE]
    # selection uses the TRAINING records only (same split as Stage 8), so no test labels leak in
    _, _, train_idx, _, _ = get_split()
    clean = df[df["record_idx"].isin(train_idx)].dropna(subset=feats)
    print(f"Selecting on {len(clean)} training records")
    X = clean[feats]
    # drop constant columns (they carry no information)
    X = X.loc[:, X.std() > 0]

    if args.method == "mi":
        Xz = (X - X.mean()) / X.std()
        selected, rel, scores = mrmr_mi(Xz, clean["label"].values, args.k)
    else:
        selected, rel, scores = mrmr_legacy(X, args.k)

    rank = pd.DataFrame([{"rank": i + 1, "feature": f, "relevance": scores[f][0],
                          "redundancy": scores[f][1], "mrmr_score": scores[f][0] - scores[f][1]}
                         for i, f in enumerate(selected)])
    out = stage_dir(6)
    rank.to_csv(os.path.join(out, "mrmr_ranking.csv"), index=False)
    df[["record_idx", "label"] + selected].to_csv(
        os.path.join(out, "ECG_Stage6_Selected_Features.csv"), index=False)
    print(rank.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = rank.iloc[::-1]
    y = np.arange(len(r)); colors = plt.cm.viridis(np.linspace(0.15, 0.9, len(r)))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.hlines(y, 0, r["relevance"], color=colors, lw=2)
    ax.scatter(r["relevance"], y, color=colors, s=120, edgecolor="k", zorder=3)
    for yy, v in zip(y, r["relevance"]):
        ax.text(v, yy + 0.3, f"{v:.3f}", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([f"{k}. {f}" for k, f in zip(r["rank"], r["feature"])])
    xl = "Relevance  I(f; class)" if args.method == "mi" else "Relevance (legacy)"
    ax.set_xlabel(xl); ax.set_title("mRMR-selected features (rank order)", fontweight="bold")
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(6), "fig10_mrmr_ranking.png"), dpi=200); plt.close()
    print(f"Stage 6 complete -> {out}")


if __name__ == "__main__":
    main()

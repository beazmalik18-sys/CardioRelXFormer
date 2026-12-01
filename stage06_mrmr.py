"""
STAGE 6: FEATURE SELECTION - Minimum Redundancy Maximum Relevance (mRMR)
(paper Section 4.6, Eq. 12-14)

Greedy (incremental) solution of  max_S [ D(S, C) - R(S) ]:
    relevance  D : I(f; C)      mutual information between a feature and the class label (Eq. 12)
    redundancy R : mean I(f; s) mutual information with the features already selected (Eq. 13)
At each step the feature with the largest  relevance - redundancy  is added (Eq. 14), until
K = 15 features are selected.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=15)
    args = ap.parse_args()

    print("===== STAGE 6: FEATURE SELECTION (mRMR, mutual information) =====")
    df = pd.read_csv(os.path.join(stage_dir(5), "ECG_Stage5_Features.csv"))
    feats = [c for c in df.columns if c not in EXCLUDE]
    # selection uses the TRAINING records only (same split as Stage 8), so no test labels leak in
    _, _, train_idx, _, _ = get_split()
    clean = df[df["record_idx"].isin(train_idx)].dropna(subset=feats)
    print(f"Selecting on {len(clean)} training records")
    X = clean[feats]
    # drop constant columns (they carry no information)
    X = X.loc[:, X.std() > 0]

    Xz = (X - X.mean()) / X.std()
    selected, rel, scores = mrmr_mi(Xz, clean["label"].values, args.k)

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
    ax.set_xlabel("Relevance  I(f; class)"); ax.set_title("mRMR-selected features (rank order)", fontweight="bold")
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(6), "fig10_mrmr_ranking.png"), dpi=200); plt.close()
    print(f"Stage 6 complete -> {out}")


if __name__ == "__main__":
    main()

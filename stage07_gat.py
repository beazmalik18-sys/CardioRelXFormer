"""
STAGE 7: GRAPH-BASED FEATURE LEARNING - Graph Attention Network (GAT) (paper Section 4.7)
Each ECG record becomes a graph: nodes = the 15 mRMR features (node value = the
z-scored feature), edges = feature pairs with |correlation| >= 0.15 (same topology
for every record). A 2-layer GAT autoencoder is trained to reconstruct the node
values (self-supervised, paper Eq. 15-16). Outputs are the learned attention
weights (feature-relationship strengths) and an 8-d embedding per record.

Input  : workdir/stage06/ECG_Stage6_Selected_Features.csv
The same graph topology is used by the GAT branch of the Stage 8 classifier.

Output : workdir/stage07/feature_graph_edges.npy   (graph used by Stage 8)
         workdir/stage07/ECG_Stage7_GAT_Embeddings.csv
         workdir/stage07/gat_attention_edges.csv
         workdir/stage07/gat_autoencoder.pt
         workdir/stage07/figures/fig11_gat_feature_network.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ecg_pipeline.common import stage_dir, fig_dir, set_seed
from ecg_pipeline.models import GATAutoencoder


def category(name):
    """Feature domain of a Stage 5 column (beat_* / imfK_* prefixes are ignored)."""
    base = name.split("_", 1)[1] if name.split("_", 1)[0] in (
        "beat", "imf1", "imf2", "imf3", "imf4", "imf5") else name
    if base.startswith("wavelet"):
        return "Wavelet"
    if base in ("skewness", "kurtosis", "variance"):
        return "Statistical"
    if base in ("psd_power", "dominant_freq") or base.startswith("spectral"):
        return "Frequency"
    if base in ("permutation_entropy", "sample_entropy", "hjorth_mobility",
                "hjorth_complexity", "fractal_dimension"):
        return "Nonlinear"
    return "Temporal"


CAT_COLORS = {"Temporal": "#2a78d6", "Statistical": "#eb6834", "Frequency": "#1baf7a",
              "Wavelet": "#eda100", "Nonlinear": "#a34ae0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--threshold", type=float, default=0.15)
    args = ap.parse_args()
    set_seed()
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader

    print("===== STAGE 7: GRAPH ATTENTION NETWORK =====")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(os.path.join(stage_dir(6), "ECG_Stage6_Selected_Features.csv"))
    cols = [c for c in df.columns if c not in ("record_idx", "label")]
    n_nodes = len(cols)
    Z = ((df[cols] - df[cols].mean()) / df[cols].std().replace(0, 1)).fillna(0)

    corr = Z.corr().abs().fillna(0).values
    edges = [[i, j] for i in range(n_nodes) for j in range(n_nodes) if i != j and corr[i, j] >= args.threshold]
    if len(edges) < n_nodes:
        print("Correlation graph too sparse - using a fully connected graph.")
        edges = [[i, j] for i in range(n_nodes) for j in range(n_nodes) if i != j]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    print(f"{n_nodes} nodes, {edge_index.shape[1]} directed edges")
    np.save(os.path.join(stage_dir(7), "feature_graph_edges.npy"), edge_index.numpy())  # used by Stage 8

    graphs = [Data(x=torch.tensor(r, dtype=torch.float).view(n_nodes, 1), edge_index=edge_index)
              for r in Z.values]
    loader = DataLoader(graphs, batch_size=64, shuffle=True)

    model = GATAutoencoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    model.train()
    for ep in range(1, args.epochs + 1):
        tot = 0.0
        for b in loader:
            b = b.to(device); opt.zero_grad()
            x_hat, _ = model(b.x, b.edge_index)
            loss = F.mse_loss(x_hat, b.x); loss.backward(); opt.step()
            tot += loss.item() * b.num_graphs
        if ep == 1 or ep % 10 == 0:
            print(f"Epoch {ep:3d}/{args.epochs} | reconstruction MSE {tot / len(graphs):.4f}")

    # embeddings + average first-layer attention (over heads and records)
    model.eval()
    embs, att_sum, att_edges = [], None, None
    with torch.no_grad():
        for b in DataLoader(graphs, batch_size=256):
            b = b.to(device)
            z, ((ei, a1), _) = model.encoder(b.x, b.edge_index, return_attention=True)
            g = b.batch.cpu().numpy()
            zc = z.cpu().numpy()
            embs.extend(zc[g == k].mean(0) for k in range(b.num_graphs))
            # map batched edges back to node ids within a graph
            ei = ei.cpu(); a = a1.mean(1).cpu()
            src = (ei[0] % n_nodes).numpy(); dst = (ei[1] % n_nodes).numpy()
            mat = np.zeros((n_nodes, n_nodes)); cnt = np.zeros((n_nodes, n_nodes))
            np.add.at(mat, (src, dst), a.numpy()); np.add.at(cnt, (src, dst), 1)
            att_sum = mat if att_sum is None else att_sum + mat
            att_edges = cnt if att_edges is None else att_edges + cnt
    att = np.divide(att_sum, att_edges, out=np.zeros_like(att_sum), where=att_edges > 0)

    out = stage_dir(7)
    emb = pd.DataFrame(np.array(embs), columns=[f"gat_embed_{i}" for i in range(len(embs[0]))])
    emb.insert(0, "label", df["label"].values); emb.insert(0, "record_idx", df["record_idx"].values)
    emb.to_csv(os.path.join(out, "ECG_Stage7_GAT_Embeddings.csv"), index=False)
    edge_rows = [{"source": cols[i], "target": cols[j], "attention": att[i, j]}
                 for i in range(n_nodes) for j in range(n_nodes) if i != j and att_edges[i, j] > 0]
    edf = pd.DataFrame(edge_rows).sort_values("attention", ascending=False)
    edf.to_csv(os.path.join(out, "gat_attention_edges.csv"), index=False)
    torch.save(model.state_dict(), os.path.join(out, "gat_autoencoder.pt"))
    print("Top-5 feature relationships:\n", edf.head(5).to_string(index=False))

    # ---- Fig. 11: circular relationship network + relevance ranking ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import FancyArrowPatch

    rank = pd.read_csv(os.path.join(stage_dir(6), "mrmr_ranking.csv"))
    order = sorted(range(n_nodes), key=lambda i: (category(cols[i]), cols[i]))
    ang = {node: 2 * np.pi * k / n_nodes for k, node in enumerate(order)}
    pos = {i: (np.cos(ang[i] - np.pi / 2), np.sin(ang[i] - np.pi / 2)) for i in range(n_nodes)}
    w = edf["attention"].values
    norm = Normalize(vmin=w.min(), vmax=w.max()); cmap = plt.cm.viridis

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [2.1, 1]})
    idx = {c: i for i, c in enumerate(cols)}
    for _, e in edf.iloc[::-1].iterrows():
        p1, p2 = np.array(pos[idx[e.source]]), np.array(pos[idx[e.target]])
        ax.add_patch(FancyArrowPatch(p1, p2, connectionstyle="arc3,rad=0.25", arrowstyle="-|>",
                                     mutation_scale=10, lw=0.6 + 3.2 * norm(e.attention),
                                     color=cmap(norm(e.attention)), alpha=0.65, zorder=1))
    for i, c in enumerate(cols):
        x, y = pos[i]
        ax.scatter(x, y, s=520, color=CAT_COLORS[category(c)], edgecolors="k", lw=1.2, zorder=3)
        deg = np.degrees(ang[i]) - 90
        deg = (deg + 180) % 360 - 180
        flip = not (-90 <= deg <= 90)
        ax.text(1.18 * x, 1.18 * y, c, fontsize=8.5, fontweight="bold", ha="right" if flip else "left",
                va="center", rotation=deg + 180 if flip else deg, rotation_mode="anchor", zorder=4)
    for rnk, (_, e) in enumerate(edf.head(5).iterrows(), 1):
        mx, my = 0.55 * (np.array(pos[idx[e.source]]) + np.array(pos[idx[e.target]]))
        ax.text(mx, my, f"#{rnk}", fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="k", lw=0.8))
    ax.set_xlim(-1.7, 1.7); ax.set_ylim(-1.7, 1.7); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("Feature relationship network (GAT attention)", fontweight="bold")
    sm = ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.02, orientation="horizontal").set_label("Attention strength")
    ax.legend(handles=[mpatches.Patch(color=c, label=k) for k, c in CAT_COLORS.items()],
              loc="upper left", title="Category", fontsize=8.5)

    r = rank.sort_values("relevance")
    ax2.barh(r["feature"], r["relevance"], color=[CAT_COLORS[category(f)] for f in r["feature"]], edgecolor="k")
    ax2.set_xlabel("Stage 6 relevance score"); ax2.set_title("Feature relevance ranking", fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"GAT feature analysis - {n_nodes} features, {len(edf)} directed relationships, "
                 f"{len(df)} ECG records", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir(7), "fig11_gat_feature_network.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Stage 7 complete -> {out}")


if __name__ == "__main__":
    main()

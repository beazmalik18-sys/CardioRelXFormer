"""
Data preparation shared by the classification stages (6, 8-11 and the ablation study).

* get_split()               - one fixed stratified 70/15/15 split for the whole pipeline
                              (also used by Stage 6, so feature selection sees training labels only)
* load_classifier_inputs()  - builds the classifier inputs:
        X : (N, C, 5000) per-record z-scored ECG (12 leads, + 5 VMD IMFs if use_vmd)
        F : (N, 15)      mRMR-selected features, z-scored with training statistics
        edge_index        feature-graph topology from Stage 7
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .common import WORKDIR, SEED, stage_dir, load_stage2, load_signal_store, zscore_records, MAX_RECORDS

SPLIT_PATH = os.path.join(WORKDIR, "split.npz")


def get_split(labels=None):
    """Return (classes, y, train, val, test). Created once, then reloaded from workdir/split.npz."""
    if labels is None:
        labels = load_stage2(in_memory=False)["labels"]
    labels = np.asarray([str(l) for l in labels])
    if os.path.exists(SPLIT_PATH):
        s = np.load(SPLIT_PATH, allow_pickle=False)
        if int(s["n"]) == len(labels):
            classes = [str(c) for c in s["classes"]]
            y = np.array([classes.index(l) for l in labels])
            return classes, y, s["train"], s["val"], s["test"]
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    np.savez(SPLIT_PATH, train=tr, val=va, test=te, classes=np.array(classes), n=len(y))
    return classes, y, tr, va, te


def load_features(n_records, train_idx):
    """Stage 6 features as an (N, n_feat) float32 array, z-scored with training statistics."""
    df = pd.read_csv(os.path.join(stage_dir(6), "ECG_Stage6_Selected_Features.csv"))
    cols = [c for c in df.columns if c not in ("record_idx", "label")]
    F = np.full((n_records, len(cols)), np.nan, dtype=np.float32)
    keep = df["record_idx"].values < n_records
    F[df["record_idx"].values[keep]] = df.loc[keep, cols].values
    mu = np.nanmean(F[train_idx], 0)
    sd = np.nanstd(F[train_idx], 0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    F = np.nan_to_num((F - mu) / sd, nan=0.0)
    return np.clip(F, -10, 10).astype(np.float32), cols


def load_edge_index():
    path = os.path.join(stage_dir(7), "feature_graph_edges.npy")
    if not os.path.exists(path):
        raise FileNotFoundError("Stage 7 output missing - run stage07_gat.py first.")
    return torch.from_numpy(np.load(path)).long()


def load_classifier_inputs(signal_source="dwt", use_vmd=False, use_features=True):
    """
    signal_source : 'dwt' (Stage 2 enhanced signal) or 'raw' (Stage 1 signal, for the ablation)
    use_vmd       : append the 5 VMD IMFs (Stage 4) as extra input channels
    use_features  : also return the Stage 6 features and Stage 7 graph for the GAT branch
    """
    if signal_source == "raw":
        raw_dir = stage_dir(1)
        if not os.path.exists(os.path.join(raw_dir, "signals.npy")):
            raise FileNotFoundError("Raw Stage 1 signals not found (needed for the 'raw' input).")
        data = load_signal_store(raw_dir, MAX_RECORDS)
    else:
        data = load_stage2()
    X = zscore_records(data["signals"].astype(np.float32))
    classes, y, tr, va, te = get_split(data["labels"])
    n = len(X)

    if use_vmd:
        modes = np.load(os.path.join(stage_dir(4), "vmd_modes.npy"), mmap_mode="r")[:n]
        modes = zscore_records(np.array(modes, dtype=np.float32))
        X = np.concatenate([X, modes[:, :, :X.shape[2]]], axis=1)

    F, feat_names, edge_index = None, [], None
    if use_features:
        F, feat_names = load_features(n, tr)
        edge_index = load_edge_index()
    return {"X": X, "F": F, "y": y, "classes": classes, "train": tr, "val": va, "test": te,
            "feature_names": feat_names, "edge_index": edge_index, "meta": data}


class ECGDataset(Dataset):
    """Indexes into shared arrays (no per-split copies). Returns (signal, features, label)."""
    def __init__(self, X, F, y, idx):
        self.X, self.F, self.y, self.idx = X, F, y, idx
        self.empty = torch.zeros(0)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        f = torch.from_numpy(self.F[i]) if self.F is not None else self.empty
        return torch.from_numpy(self.X[i]), f, int(self.y[i])

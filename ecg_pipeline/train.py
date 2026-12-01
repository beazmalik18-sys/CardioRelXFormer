"""Training, prediction and metric helpers shared by Stage 8-11 and the ablation study."""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix,
                             roc_auc_score, matthews_corrcoef, f1_score)
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader

from .common import SEED, stage_dir
from .data import ECGDataset, load_classifier_inputs
from .models import build_classifier


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def class_weights(y_train, n_classes, cap=10.0):
    present = np.unique(y_train)
    w = np.ones(n_classes)
    w[present] = compute_class_weight("balanced", classes=present, y=y_train)
    return torch.clamp(torch.tensor(w, dtype=torch.float32), max=cap)


def _batch(b, dev):
    x, f, y = b
    f = f.to(dev) if f.numel() else None
    return x.to(dev), f, y.to(dev)


def predict_probs(model, inp, idx, batch_size=64):
    dev = next(model.parameters()).device
    model.eval(); out = []
    with torch.no_grad():
        for b in DataLoader(ECGDataset(inp["X"], inp["F"], inp["y"], idx), batch_size=batch_size):
            x, f, _ = _batch(b, dev)
            out.append(torch.softmax(model(x, f), 1).cpu().numpy())
    return np.concatenate(out)


def train_model(model, inp, out_dir, epochs=15, lr=1e-3, weight_decay=1e-4, batch_size=32,
                log=print):
    """Class-weighted cross-entropy, AdamW + cosine LR, best epoch by validation macro-F1."""
    dev = device(); model.to(dev)
    n_classes = len(inp["classes"])
    tr, va = inp["train"], inp["val"]
    g = torch.Generator(); g.manual_seed(SEED)
    train_dl = DataLoader(ECGDataset(inp["X"], inp["F"], inp["y"], tr), batch_size=batch_size,
                          shuffle=True, generator=g)
    val_dl = DataLoader(ECGDataset(inp["X"], inp["F"], inp["y"], va), batch_size=batch_size)
    crit = nn.CrossEntropyLoss(weight=class_weights(inp["y"][tr], n_classes).to(dev))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                            weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, hist = -1.0, []
    for ep in range(1, epochs + 1):
        model.train(); run = 0.0
        for b in train_dl:
            x, f, y = _batch(b, dev)
            opt.zero_grad(); loss = crit(model(x, f), y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            run += loss.item() * len(y)
        sched.step()
        model.eval(); vl, P, T = 0.0, [], []
        with torch.no_grad():
            for b in val_dl:
                x, f, y = _batch(b, dev)
                lo = model(x, f); vl += crit(lo, y).item() * len(y)
                P.append(lo.argmax(1).cpu()); T.append(y.cpu())
        P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
        f1 = f1_score(T, P, average="macro", labels=range(n_classes), zero_division=0)
        hist.append({"epoch": ep, "train_loss": run / len(tr), "val_loss": vl / len(va),
                     "val_acc": float((P == T).mean()), "val_macro_f1": f1})
        log(f"Epoch {ep:3d}/{epochs} | train_loss {hist[-1]['train_loss']:.4f} | "
            f"val_loss {hist[-1]['val_loss']:.4f} | val_macro_f1 {f1:.4f}")
        torch.save(model.state_dict(), os.path.join(out_dir, "last_epoch.pt"))
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), os.path.join(out_dir, "best_model.pt"))
            log(f"  -> new best model (val_macro_f1={f1:.4f})")
    model.load_state_dict(torch.load(os.path.join(out_dir, "best_model.pt"), map_location=dev))
    return model, pd.DataFrame(hist)


def compute_metrics(true, probs, classes):
    n = len(classes); pred = probs.argmax(1)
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
    overall = {"Accuracy": accuracy_score(true, pred),
               "Macro F1": f1_score(true, pred, average="macro", labels=range(n), zero_division=0),
               "Weighted F1": f1_score(true, pred, average="weighted", labels=range(n), zero_division=0),
               "Macro ROC-AUC": float(aucs[ok].mean()) if ok.any() else np.nan,
               "Weighted ROC-AUC": float(np.average(aucs[ok], weights=sup[ok])) if ok.any() else np.nan,
               "MCC": matthews_corrcoef(true, pred)}
    return per, {k: round(float(v), 4) for k, v in overall.items()}, cm


# ---------------------------------------------------------------------------
# Re-loading the trained Stage 8 model (used by Stages 9-11)
# ---------------------------------------------------------------------------
def load_stage8():
    """Return (model, inputs, config) for the model trained in Stage 8."""
    d = stage_dir(8)
    cfg = json.load(open(os.path.join(d, "run_config.json")))
    inp = load_classifier_inputs(cfg["signal_source"], cfg["use_vmd"], cfg["use_features"])
    model = build_classifier(cfg["model"], len(inp["classes"]), in_channels=inp["X"].shape[1],
                             edge_index=inp["edge_index"], n_feat_nodes=len(inp["feature_names"]),
                             use_gat=cfg.get("use_gat", True),
                             use_transformer=cfg.get("use_transformer", True))
    dev = device()
    model.load_state_dict(torch.load(os.path.join(d, "best_model.pt"), map_location=dev))
    return model.to(dev).eval(), inp, cfg

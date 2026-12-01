"""
STAGE 8: DEEP CLASSIFICATION
Trains the 5-class classifier on the 12-lead ECG (Stage 2 signals, per-record z-score).

  --model ecgfounder       (default - the configuration that produced the reported
                            PTB-XL results) Net1D backbone initialised from the public
                            ECGFounder 12-lead checkpoint and fully fine-tuned.
  --model cnn_transformer  CNN front-end + 4-layer Transformer encoder, trained from scratch.

Split   : stratified 70 / 15 / 15 (train / val / test), seed 42; indices are saved so
          Stages 9-11 evaluate exactly the same test set.
Loss    : cross-entropy with 'balanced' class weights (capped at 10) for class imbalance.
Output  : workdir/stage08/best_model.pt, last_epoch.pt, split.npz, history.csv, run_config.json
          workdir/stage08/figures/fig12_training_curves.png
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader

from ecg_pipeline.common import stage_dir, fig_dir, load_stage2, zscore_records, set_seed, save_json, SEED
from ecg_pipeline.models import build_classifier, get_ecgfounder_checkpoint


class ECGDataset(Dataset):
    """Indexes into one shared array, so the data are not copied per split."""
    def __init__(self, signals, labels, idx):
        self.x, self.y, self.idx = signals, labels, idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        return torch.from_numpy(self.x[i]), int(self.y[i])


def prepare_data():
    """Load signals, encode labels and create (or reload) the fixed split."""
    data = load_stage2()
    X = zscore_records(data["signals"].astype(np.float32))
    split_path = os.path.join(stage_dir(8), "split.npz")
    if os.path.exists(split_path):
        s = np.load(split_path, allow_pickle=False)
        classes = [str(c) for c in s["classes"]]
        y = np.array([classes.index(l) for l in data["labels"]])
        return X, y, classes, s["train"], s["val"], s["test"], data
    le = LabelEncoder(); y = le.fit_transform(data["labels"])
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
    np.savez(split_path, train=tr, val=va, test=te, classes=le.classes_.astype(str))
    return X, y, [str(c) for c in le.classes_], tr, va, te, data


def load_trained_model(device):
    """Rebuild the Stage 8 model and load best_model.pt (used by Stages 9-11)."""
    cfg_path = os.path.join(stage_dir(8), "run_config.json")
    import json
    cfg = json.load(open(cfg_path))
    model = build_classifier(cfg["model"], cfg["n_classes"])
    model.load_state_dict(torch.load(os.path.join(stage_dir(8), "best_model.pt"), map_location=device))
    return model.to(device).eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["ecgfounder", "cnn_transformer"], default="ecgfounder")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=None, help="default 1e-4 (ecgfounder) / 1e-3 (cnn_transformer)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_pretrained", action="store_true", help="ecgfounder without pretrained weights")
    args = ap.parse_args()
    set_seed()
    lr = args.lr or (1e-4 if args.model == "ecgfounder" else 1e-3)
    wd = 1e-5 if args.model == "ecgfounder" else 1e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"===== STAGE 8: CLASSIFIER ({args.model}) on {device} =====")
    if device.type == "cpu":
        print("WARNING: no GPU found - training will be very slow (Colab: Runtime > Change runtime type > GPU).")

    X, y, classes, tr, va, te, _ = prepare_data()
    n_classes = len(classes)
    print("Classes:", dict(enumerate(classes)))
    for name, ix in [("train", tr), ("val", va), ("test", te)]:
        print(f"  {name}: {len(ix)}  " + ", ".join(f"{c}={n}" for c, n in zip(classes, np.bincount(y[ix], minlength=n_classes))))

    present = np.unique(y[tr])
    w = np.ones(n_classes)
    w[present] = compute_class_weight("balanced", classes=present, y=y[tr])
    weights = torch.clamp(torch.tensor(w, dtype=torch.float32), max=10.0).to(device)
    print("Class weights:", dict(zip(classes, weights.cpu().numpy().round(2))))

    out = stage_dir(8)
    ckpt = None
    if args.model == "ecgfounder" and not args.no_pretrained:
        ckpt = get_ecgfounder_checkpoint(out)
    model = build_classifier(args.model, n_classes, ckpt).to(device)
    save_json({"model": args.model, "n_classes": n_classes, "classes": classes, "epochs": args.epochs,
               "lr": lr, "weight_decay": wd, "batch_size": args.batch_size, "seed": SEED,
               "pretrained": bool(ckpt)}, os.path.join(out, "run_config.json"))

    g = torch.Generator(); g.manual_seed(SEED)
    train_dl = DataLoader(ECGDataset(X, y, tr), batch_size=args.batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(ECGDataset(X, y, va), batch_size=args.batch_size)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss(weight=weights)
    hist, best = [], -1.0
    for ep in range(1, args.epochs + 1):
        model.train(); run = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            run += loss.item() * len(xb)
        sched.step()
        model.eval(); vl, P, T = 0.0, [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(device), yb.to(device)
                lo = model(xb); vl += crit(lo, yb).item() * len(xb)
                P.append(lo.argmax(1).cpu()); T.append(yb.cpu())
        P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
        f1 = f1_score(T, P, average="macro", labels=range(n_classes), zero_division=0)
        hist.append({"epoch": ep, "train_loss": run / len(tr), "val_loss": vl / len(va),
                     "val_acc": float((P == T).mean()), "val_macro_f1": f1})
        print(f"Epoch {ep:3d}/{args.epochs} | train_loss {hist[-1]['train_loss']:.4f} | "
              f"val_loss {hist[-1]['val_loss']:.4f} | val_macro_f1 {f1:.4f}")
        torch.save(model.state_dict(), os.path.join(out, "last_epoch.pt"))
        if f1 > best:
            best = f1
            torch.save(model.state_dict(), os.path.join(out, "best_model.pt"))
            print(f"  -> new best model (val_macro_f1={f1:.4f})")
    h = pd.DataFrame(hist); h.to_csv(os.path.join(out, "history.csv"), index=False)

    # quick test report (full evaluation is Stage 11)
    model.load_state_dict(torch.load(os.path.join(out, "best_model.pt"), map_location=device)); model.eval()
    P, T = [], []
    with torch.no_grad():
        for xb, yb in DataLoader(ECGDataset(X, y, te), batch_size=args.batch_size):
            P.append(model(xb.to(device)).argmax(1).cpu()); T.append(yb)
    print(classification_report(torch.cat(T), torch.cat(P), labels=range(n_classes),
                                target_names=classes, digits=4, zero_division=0))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(h.epoch, h.train_loss, "o-", color="#2a78d6", label="Train loss")
    ax1.plot(h.epoch, h.val_loss, "o-", color="#eb6834", label="Val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(loc="upper left"); ax1.grid(axis="y", ls="--", alpha=0.4)
    ax2 = ax1.twinx(); ax2.plot(h.epoch, h.val_macro_f1, "s-", color="#1baf7a", label="Val macro F1")
    ax2.set_ylabel("Val macro F1"); ax2.legend(loc="upper right")
    plt.title(f"Training loss and validation macro-F1 ({args.model}, {args.epochs} epochs)")
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(8), "fig12_training_curves.png"), dpi=200); plt.close()
    print(f"Stage 8 complete -> {out}")


if __name__ == "__main__":
    main()

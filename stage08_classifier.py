"""
STAGE 8: DEEP FEATURE CLASSIFICATION - CardioRelXFormer (paper Section 3.8)

Default model "cardiorelxformer" combines both representations of each record:
  * signal branch  : 12-lead DWT-enhanced ECG + 5 VMD IMFs (17 channels) -> 4 CNN blocks
                     -> local morphology tokens (Eq. 17)
  * feature branch : the 15 mRMR features (Stage 6) on the feature graph (Stage 7) -> 2 GAT
                     layers -> one graph-enhanced token per feature (Eq. 15-16)
  * fusion         : [CLS] + signal tokens + feature tokens -> 4-layer Transformer encoder
                     (Eq. 18) -> CLS -> Softmax over NORM / MI / STTC / CD / HYP (Eq. 21-22)

Other models (baselines / comparison):
  --model cnn_transformer   signal branch + Transformer only (no GAT features)
  --model ecgfounder        pretrained ECGFounder Net1D backbone, fine-tuned on the signal

Split  : stratified 70 / 15 / 15 (seed 42), stored in workdir/split.npz and shared by Stages 6-11.
Loss   : cross-entropy with 'balanced' class weights (capped at 10) against class imbalance.
Output : workdir/stage08/best_model.pt, history.csv, run_config.json
         workdir/stage08/figures/fig12_training_curves.png
"""
import argparse
import os

import numpy as np
import torch
from sklearn.metrics import classification_report

from ecg_pipeline.common import stage_dir, fig_dir, set_seed, save_json, SEED
from ecg_pipeline.data import load_classifier_inputs
from ecg_pipeline.models import build_classifier, get_ecgfounder_checkpoint, MODEL_NAMES
from ecg_pipeline.train import train_model, predict_probs, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODEL_NAMES, default="cardiorelxformer")
    ap.add_argument("--epochs", type=int, default=None, help="default 30 (15 for ecgfounder)")
    ap.add_argument("--lr", type=float, default=None, help="default 1e-3 (1e-4 for ecgfounder)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_vmd", action="store_true", help="do not add the 5 VMD IMFs (Stage 4) as input channels")
    ap.add_argument("--no_pretrained", action="store_true", help="ecgfounder without pretrained weights")
    args = ap.parse_args()
    set_seed()
    fm = args.model == "ecgfounder"
    epochs = args.epochs or (15 if fm else 30)
    lr = args.lr or (1e-4 if fm else 1e-3)
    wd = 1e-5 if fm else 1e-4
    use_features = args.model == "cardiorelxformer"
    use_vmd = not args.no_vmd and not fm

    dev = device()
    print(f"===== STAGE 8: CLASSIFIER ({args.model}) on {dev} =====")
    if dev.type == "cpu":
        print("WARNING: no GPU found - training will be slow (Colab: Runtime > Change runtime type > GPU).")

    inp = load_classifier_inputs("dwt", use_vmd, use_features)
    classes, y = inp["classes"], inp["y"]
    print("Classes:", dict(enumerate(classes)))
    for name in ("train", "val", "test"):
        ix = inp[name]
        print(f"  {name}: {len(ix)}  " + ", ".join(
            f"{c}={k}" for c, k in zip(classes, np.bincount(y[ix], minlength=len(classes)))))
    if use_features:
        print(f"Feature branch: {len(inp['feature_names'])} nodes, {inp['edge_index'].shape[1]} edges")

    out = stage_dir(8)
    ckpt = get_ecgfounder_checkpoint(out) if fm and not args.no_pretrained else None
    model = build_classifier(args.model, len(classes), in_channels=inp["X"].shape[1],
                             edge_index=inp["edge_index"], n_feat_nodes=len(inp["feature_names"]),
                             checkpoint=ckpt)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_par / 1e6:.2f} M")
    save_json({"model": args.model, "signal_source": "dwt", "use_vmd": use_vmd,
               "use_features": use_features, "classes": classes, "epochs": epochs, "lr": lr,
               "weight_decay": wd, "batch_size": args.batch_size, "seed": SEED,
               "pretrained": bool(ckpt), "parameters": n_par}, os.path.join(out, "run_config.json"))

    model, h = train_model(model, inp, out, epochs, lr, wd, args.batch_size)
    h.to_csv(os.path.join(out, "history.csv"), index=False)

    probs = predict_probs(model, inp, inp["test"])
    print(classification_report(y[inp["test"]], probs.argmax(1), labels=range(len(classes)),
                                target_names=classes, digits=4, zero_division=0))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(h.epoch, h.train_loss, "o-", color="#2a78d6", label="Train loss")
    ax1.plot(h.epoch, h.val_loss, "o-", color="#eb6834", label="Val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.legend(loc="upper left")
    ax1.grid(axis="y", ls="--", alpha=0.4)
    ax2 = ax1.twinx(); ax2.plot(h.epoch, h.val_macro_f1, "s-", color="#1baf7a", label="Val macro F1")
    ax2.set_ylabel("Val macro F1"); ax2.legend(loc="upper right")
    plt.title(f"Training loss and validation macro-F1 over {epochs} epochs")
    plt.tight_layout(); plt.savefig(os.path.join(fig_dir(8), "fig12_training_curves.png"), dpi=200); plt.close()
    print(f"Stage 8 complete -> {out}")


if __name__ == "__main__":
    main()
